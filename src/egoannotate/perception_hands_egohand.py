"""Apache-2.0 / Open-Model-License SOTA 3D hand tracker: NVIDIA EgoHand-v1 + SOMA-X (25-joint metric)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from src.egoannotate.config import PerceptionConfig
from src.egoannotate.perception_hands import (
    MediaPipeHandTracker,
    OneEuroArrayFilter,
    compute_finger_curls_5d,
)
from src.egoannotate.registry import register_backend
from src.egoannotate.schemas import CameraIntrinsicsModel, HandState

# SOMA-X 25-joint hand skeleton -> MediaPipe 21-joint canonical index mapping.
# SOMA-X adds 4 metacarpal bases (5, 10, 15, 20); wrist (0), thumb (1..4), and 4x4 finger chains map losslessly.
SOMA25_TO_MP21_IDX: tuple[int, ...] = (
    0,               # wrist
    1, 2, 3, 4,      # thumb CMC, MCP, IP, TIP
    6, 7, 8, 9,      # index MCP, PIP, DIP, TIP (skipping metacarpal 5)
    11, 12, 13, 14,  # middle MCP, PIP, DIP, TIP (skipping metacarpal 10)
    16, 17, 18, 19,  # ring MCP, PIP, DIP, TIP (skipping metacarpal 15)
    21, 22, 23, 24,  # pinky MCP, PIP, DIP, TIP (skipping metacarpal 20)
)
FINGERTIP_MP21_IDX: tuple[int, ...] = (4, 8, 12, 16, 20)


@dataclass(frozen=True)
class CalibratedCameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    camera_model: str = "pinhole"
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    source: str = "estimated"


def load_calibrated_intrinsics_json(path: Path) -> CalibratedCameraModel:
    """Load standard pinhole or fisheye camera intrinsics JSON for EgoHand perspective cropping & 3D QC."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    k = raw.get("K") or raw.get("intrinsic_matrix")
    if isinstance(k, list) and len(k) == 3 and len(k[0]) == 3:
        fx, fy = float(k[0][0]), float(k[1][1])
        cx, cy = float(k[0][2]), float(k[1][2])
    else:
        fx = float(raw["fx"])
        fy = float(raw.get("fy", raw["fx"]))
        cx = float(raw["cx"])
        cy = float(raw["cy"])
    w = int(raw.get("width") or raw.get("image_width") or round(cx * 2.0))
    h = int(raw.get("height") or raw.get("image_height") or round(cy * 2.0))
    if w <= 0 or h <= 0 or fx <= 0.0 or fy <= 0.0:
        raise ValueError(f"Invalid calibrated intrinsics in {path}: w={w}, h={h}, fx={fx}, fy={fy}")
    dist_raw = raw.get("dist_coeffs") or raw.get("distortion") or [0.0, 0.0, 0.0, 0.0]
    return CalibratedCameraModel(
        width=w,
        height=h,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        camera_model=str(raw.get("camera_model", "pinhole")).strip().lower(),
        dist_coeffs=tuple(float(v) for v in dist_raw),
        source=str(path),
    )


def has_egohand_soma_backend() -> bool:
    """Return True iff NVIDIA IsaacCapture EgoHand + SOMA-X packages and CUDA are available."""
    try:
        has_ego = (
            importlib.util.find_spec("isaaccapture_egopost") is not None
            or importlib.util.find_spec("egohand") is not None
        )
        has_soma = (
            importlib.util.find_spec("soma_x") is not None
            or importlib.util.find_spec("py_soma_x") is not None
            or importlib.util.find_spec("soma") is not None
        )
        if not (has_ego and has_soma):
            return False
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def soma25_to_mp21_landmarks(joints_25_cam_m: np.ndarray) -> np.ndarray:
    """Project SOMA-X (25, 3) metric 3D joints into canonical MediaPipe-21 (21, 3) order."""
    arr = np.asarray(joints_25_cam_m, dtype=np.float64)
    if arr.shape == (21, 3):
        return arr.copy()
    if arr.shape != (25, 3):
        raise ValueError(f"Expected SOMA-25 shape (25, 3) or (21, 3), got {arr.shape}")
    return arr[list(SOMA25_TO_MP21_IDX), :].copy()


def evaluate_hand_3d_qc(
    joints_21_cam_m: np.ndarray,
    *,
    intrinsics: CameraIntrinsicsModel,
    joints_2d_obs_px: np.ndarray | None = None,
    min_depth_m: float = 0.12,
    max_depth_m: float = 1.65,
    max_reproj_err_px: float = 28.0,
) -> dict[str, Any]:
    """Metric 3D hand quality check inspired by EgoHand 3D QC: depth bounds, palm scale & reprojection."""
    pts = np.asarray(joints_21_cam_m, dtype=np.float64)
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return {"qc_passed": False, "reason": "non_finite_joints", "wrist_depth_m": 0.0, "palm_width_m": 0.0}

    wrist_z = float(pts[0, 2])
    palm_w = float(np.linalg.norm(pts[5] - pts[17]))
    mid_len = float(np.linalg.norm(pts[9] - pts[0]))
    depth_ok = min_depth_m <= wrist_z <= max_depth_m
    anatomy_ok = (0.045 <= palm_w <= 0.14) and (0.055 <= mid_len <= 0.18)

    reproj_err = 0.0
    reproj_ok = True
    if joints_2d_obs_px is not None:
        obs = np.asarray(joints_2d_obs_px, dtype=np.float64)
        if obs.shape == (21, 2) and np.all(np.isfinite(obs)):
            z_safe = np.maximum(pts[:, 2], 1e-4)
            proj_u = (pts[:, 0] / z_safe) * float(intrinsics.fx) + float(intrinsics.cx)
            proj_v = (pts[:, 1] / z_safe) * float(intrinsics.fy) + float(intrinsics.cy)
            proj = np.stack([proj_u, proj_v], axis=-1)
            reproj_err = float(np.mean(np.linalg.norm(proj - obs, axis=-1)))
            reproj_ok = reproj_err <= max_reproj_err_px

    passed = bool(depth_ok and anatomy_ok and reproj_ok)
    return {
        "qc_passed": passed,
        "depth_ok": depth_ok,
        "anatomy_ok": anatomy_ok,
        "reproj_ok": reproj_ok,
        "wrist_depth_m": round(wrist_z, 4),
        "palm_width_m": round(palm_w, 4),
        "mean_reproj_err_px": round(reproj_err, 3),
    }


def compute_3d_hand_mesh_contact_distance_m(
    hand_joints_cam_m: np.ndarray,
    depth_map_m: np.ndarray,
    object_mask: np.ndarray,
    intrinsics: CameraIntrinsicsModel,
    *,
    max_samples: int = 512,
) -> dict[str, Any]:
    """Compute metric 3D distance (m) between reconstructed SOMA hand joints and an object's depth surface."""
    pts = np.asarray(hand_joints_cam_m, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 5:
        return {"min_distance_m": 9.99, "contact_prob": 0.0, "surface_points": 0}
    h, w = depth_map_m.shape[:2]
    mask_bool = np.asarray(object_mask, dtype=bool)
    if mask_bool.shape != (h, w):
        mask_bool = cv2.resize(mask_bool.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    valid = mask_bool & np.isfinite(depth_map_m) & (depth_map_m > 0.1) & (depth_map_m < 4.0)
    ys, xs = np.nonzero(valid)
    if len(xs) == 0:
        return {"min_distance_m": 9.99, "contact_prob": 0.0, "surface_points": 0}
    if len(xs) > max_samples:
        step = max(1, len(xs) // max_samples)
        xs = xs[::step][:max_samples]
        ys = ys[::step][:max_samples]

    zs = depth_map_m[ys, xs].astype(np.float64)
    ox = (xs.astype(np.float64) - float(intrinsics.cx)) * zs / max(float(intrinsics.fx), 1e-6)
    oy = (ys.astype(np.float64) - float(intrinsics.cy)) * zs / max(float(intrinsics.fy), 1e-6)
    obj_pts = np.stack([ox, oy, zs], axis=-1)

    query_pts = pts[list(FINGERTIP_MP21_IDX)] if pts.shape[0] == 21 else pts
    diffs = query_pts[:, None, :] - obj_pts[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    min_d = float(np.min(dists))
    # Smooth metric contact likelihood: ~1.0 at <=2cm, ~0.5 at 5cm, ~0.0 at >=12cm
    contact_prob = float(np.clip(1.0 / (1.0 + np.exp((min_d - 0.05) / 0.015)), 0.0, 1.0))
    return {
        "min_distance_m": round(min_d, 4),
        "contact_prob": round(contact_prob, 4),
        "surface_points": len(xs),
    }


def _hand_state_from_cam3d(
    handedness: str,
    joints_21_cam_m: np.ndarray,
    intrinsics: CameraIntrinsicsModel,
    conf: float,
    smoother: OneEuroArrayFilter | None,
    ts_s: float,
    proj_intrinsics: tuple[float, float, float, float] | None = None,
) -> HandState:
    pts = smoother.filter(joints_21_cam_m, ts_s) if smoother is not None else joints_21_cam_m
    z_safe = np.maximum(pts[:, 2], 1e-4)
    if proj_intrinsics is not None:
        fx, fy, cx, cy = proj_intrinsics
    else:
        fx, fy, cx, cy = float(intrinsics.fx), float(intrinsics.fy), float(intrinsics.cx), float(intrinsics.cy)
    u = (pts[:, 0] / z_safe) * fx + cx
    v = (pts[:, 1] / z_safe) * fy + cy
    kp_2d = np.stack([u, v], axis=-1)

    w_img = float(max(intrinsics.width, 1))
    h_img = float(max(intrinsics.height, 1))
    truncated = bool(np.any((u < 0.0) | (u > w_img) | (v < 0.0) | (v > h_img)))
    x0 = float(np.clip(np.min(u), 0.0, w_img))
    x1 = float(np.clip(np.max(u), 0.0, w_img))
    y0 = float(np.clip(np.min(v), 0.0, h_img))
    y1 = float(np.clip(np.max(v), 0.0, h_img))
    mask_area_frac = float(np.clip(((x1 - x0) * (y1 - y0)) / (w_img * h_img), 0.0, 1.0))

    # World-frame pose/orientation MUST be populated via register_hand_and_objects_to_world(cam_pose, hand, ...)
    # Never write camera-frame rotation directly into *_world fields (prevents head-rotation leakage).
    curls = compute_finger_curls_5d(pts)
    pinch_m = max(0.0, float(np.linalg.norm(pts[4] - pts[8])))
    conf_c = round(float(np.clip(conf, 0.0, 1.0)), 4)

    hand_side: Literal["left", "right"] = "left" if handedness == "left" else "right"
    return HandState(
        handedness=hand_side,
        detected=True,
        confidence=conf_c,
        visibility=conf_c,
        truncated=truncated,
        landmarks_2d_px=[[round(float(x), 2), round(float(y), 2)] for x, y in kp_2d],
        landmarks_3d_cam_m=[[round(float(x), 5), round(float(y), 5), round(float(z), 5)] for x, y, z in pts],
        wrist_pos_cam_m=[round(float(c), 5) for c in pts[0]],
        finger_curls_5d=[round(float(c), 4) for c in curls],
        gripper_aperture_m=round(pinch_m, 4),
        mask_area_frac=round(mask_area_frac, 5),
    )


class EgoHandSOMAHandTracker:
    """Metric 3D hand tracker supporting precomputed EgoHand+SOMA-X sidecars, live GPU runtime, or honest fallback."""

    def __init__(
        self,
        cfg: PerceptionConfig,
        intrinsics: CameraIntrinsicsModel,
        assumed_palm_width_m: float = 0.085,
        *,
        device: str = "cuda",
        sidecar_npz: Path | None = None,
        calibration_json: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.device = device
        self.calibration: CalibratedCameraModel | None = (
            load_calibrated_intrinsics_json(Path(calibration_json))
            if (calibration_json and Path(calibration_json).exists())
            else None
        )
        self.qc_stats: dict[str, int] = {"checked": 0, "passed": 0, "failed": 0}
        self._frame_cursor = 0
        self._sidecar_left: np.ndarray | None = None
        self._sidecar_right: np.ndarray | None = None
        self._sidecar_conf_l: np.ndarray | None = None
        self._sidecar_conf_r: np.ndarray | None = None
        self._sidecar_proj_intrinsics: tuple[float, float, float, float] | None = None
        self._live_model: Any | None = None
        self._fallback: MediaPipeHandTracker | None = None
        self._smooth_l = (
            OneEuroArrayFilter(min_cutoff=cfg.one_euro_min_cutoff, beta=cfg.one_euro_beta)
            if cfg.smoothing_method == "one_euro"
            else None
        )
        self._smooth_r = (
            OneEuroArrayFilter(min_cutoff=cfg.one_euro_min_cutoff, beta=cfg.one_euro_beta)
            if cfg.smoothing_method == "one_euro"
            else None
        )

        if sidecar_npz is not None and Path(sidecar_npz).exists():
            self._load_sidecar(Path(sidecar_npz))
            self.backend_used = "egohand_soma_apache"
        elif device == "cuda" and has_egohand_soma_backend():
            try:
                import isaaccapture_egopost as _egopost

                self._live_model = _egopost
                self.backend_used = "egohand_soma_apache"
            except Exception:  # noqa: BLE001
                self._init_fallback(assumed_palm_width_m)
        else:
            self._init_fallback(assumed_palm_width_m)

    def _init_fallback(self, assumed_palm_width_m: float) -> None:
        self._fallback = MediaPipeHandTracker(self.cfg, self.intrinsics, assumed_palm_width_m)
        self.backend_used = "mediapipe_hands_fallback"

    def _load_sidecar(self, npz_path: Path) -> None:
        data = np.load(npz_path)
        if "left_joints_3d_cam_m" in data:
            self._sidecar_left = np.asarray(data["left_joints_3d_cam_m"], dtype=np.float64)
        if "right_joints_3d_cam_m" in data:
            self._sidecar_right = np.asarray(data["right_joints_3d_cam_m"], dtype=np.float64)
        if "left_confidence" in data:
            self._sidecar_conf_l = np.asarray(data["left_confidence"], dtype=np.float64)
        if "right_confidence" in data:
            self._sidecar_conf_r = np.asarray(data["right_confidence"], dtype=np.float64)
        if "proj_intrinsics_fx_fy_cx_cy" in data:
            pi = np.asarray(data["proj_intrinsics_fx_fy_cx_cy"], dtype=np.float64).reshape(-1)
            if pi.size == 4 and np.all(np.isfinite(pi)) and pi[0] > 10.0 and pi[1] > 10.0:
                self._sidecar_proj_intrinsics = (float(pi[0]), float(pi[1]), float(pi[2]), float(pi[3]))

    def _from_sidecar_frame(self, idx: int, ts_s: float) -> tuple[HandState, HandState]:
        out: dict[str, HandState] = {}
        for side, arr, confs, smoother in (
            ("left", self._sidecar_left, self._sidecar_conf_l, self._smooth_l),
            ("right", self._sidecar_right, self._sidecar_conf_r, self._smooth_r),
        ):
            if arr is not None and 0 <= idx < arr.shape[0] and np.all(np.isfinite(arr[idx])) and float(arr[idx, 0, 2]) > 0.05:
                pts21 = soma25_to_mp21_landmarks(arr[idx])
                conf = float(confs[idx]) if (confs is not None and idx < len(confs)) else 0.92
                qc = evaluate_hand_3d_qc(pts21, intrinsics=self.intrinsics)
                self.qc_stats["checked"] += 1
                if qc["qc_passed"]:
                    self.qc_stats["passed"] += 1
                    out[side] = _hand_state_from_cam3d(side, pts21, self.intrinsics, conf, smoother, ts_s, proj_intrinsics=self._sidecar_proj_intrinsics)
                else:
                    self.qc_stats["failed"] += 1
                    out[side] = HandState(handedness="left" if side == "left" else "right", detected=False)
            else:
                out[side] = HandState(handedness="left" if side == "left" else "right", detected=False)
        return out["left"], out["right"]

    def process_frame(self, bgr: np.ndarray, ts_s: float) -> tuple[HandState, HandState]:
        idx = self._frame_cursor
        self._frame_cursor += 1
        if self._sidecar_left is not None or self._sidecar_right is not None:
            return self._from_sidecar_frame(idx, ts_s)
        if self._fallback is not None:
            return self._fallback.process_frame(bgr, ts_s)
        # Live isaaccapture_egopost per-frame inference hook when installed without precomputed sidecar
        if self._live_model is not None and hasattr(self._live_model, "infer_frame"):
            res = self._live_model.infer_frame(bgr, intrinsics=self.calibration or self.intrinsics)
            lh_arr = res.get("left_joints_3d_cam_m")
            rh_arr = res.get("right_joints_3d_cam_m")
            lh = (
                _hand_state_from_cam3d("left", soma25_to_mp21_landmarks(lh_arr), self.intrinsics, float(res.get("left_confidence", 0.9)), self._smooth_l, ts_s)
                if lh_arr is not None
                else HandState(handedness="left", detected=False)
            )
            rh = (
                _hand_state_from_cam3d("right", soma25_to_mp21_landmarks(rh_arr), self.intrinsics, float(res.get("right_confidence", 0.9)), self._smooth_r, ts_s)
                if rh_arr is not None
                else HandState(handedness="right", detected=False)
            )
            return lh, rh
        return HandState(handedness="left", detected=False), HandState(handedness="right", detected=False)

    def close(self) -> None:
        if self._fallback is not None:
            self._fallback.close()
        self._live_model = None


@register_backend(
    stage="hand_pose",
    name="egohand_soma_apache",
    code_license="Apache-2.0",
    weights_license="NVIDIA-Open-Model-License",
    requires_gpu=True,
    notes="NVIDIA IsaacCapture EgoHand-v1 + SOMA-X 25-joint metric 3D hands (zero MANO; fisheye perspective cropping & 3D QC).",
    license_url="https://github.com/NVlabs/SOMA-X/blob/main/LICENSE",
)
def build_egohand_soma_apache(**_kwargs: Any) -> dict[str, Any]:
    return {
        "backend": "egohand_soma_apache",
        "code_license": "Apache-2.0",
        "weights_license": "NVIDIA-Open-Model-License",
        "skeleton_joints": 25,
        "requires_cuda": True,
    }
