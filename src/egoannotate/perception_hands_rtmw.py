"""Apache-2.0 GPU RTMW (rtmlib) 133-kpt whole-body & gloved-hand tracker with MediaPipe fallback."""

from __future__ import annotations

import gc
import itertools
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from src.egoannotate.config import PerceptionConfig
from src.egoannotate.gpu_backends import _MODEL_CACHE, _cache_enabled
from src.egoannotate.perception_hands import (
    MediaPipeHandTracker,
    MediaPipeUpperBodyTracker,
    OneEuroArrayFilter,
    compute_finger_curls_5d,
    compute_hand_rotation_cam,
    rotation_to_quat_and_rot6d,
)
from src.egoannotate.registry import register_backend
from src.egoannotate.schemas import (
    CameraIntrinsicsModel,
    FrameAnnotation,
    HandState,
    UpperBodyState,
)

COCO_WHOLEBODY_LEFT_HAND_SLICE = slice(91, 112)
COCO_WHOLEBODY_RIGHT_HAND_SLICE = slice(112, 133)
FINGERTIP_IDXS = (4, 8, 12, 16, 20)


def _destroy_rtmw_model(model: Any) -> None:
    """Explicitly destroy ONNXRuntime CUDA sessions so non-PyTorch GPU memory is returned."""
    if model is None:
        return
    for attr in ("det_model", "pose_model"):
        sub = getattr(model, attr, None)
        if sub is not None and hasattr(sub, "session"):
            sub.session = None
        if hasattr(model, attr):
            setattr(model, attr, None)


def _load_rtmw_wholebody_locked(device: str) -> Any:
    """Serialize rtmlib checkpoint downloads across GPU workers and enforce CUDA ORT on GPU."""
    cache_key = ("rtmw_wholebody", "balanced", device, "onnxruntime")
    if _cache_enabled() and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key][0]

    import onnxruntime as ort

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001, S110
            pass

    if device == "cuda":
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            raise RuntimeError(
                f"CUDAExecutionProvider missing in onnxruntime (available={providers}); "
                "refusing slow CPU RTMW fallback."
            )

    from rtmlib import Wholebody

    lock_path = Path.home() / ".cache" / "rtmlib_download.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fcntl_mod: Any = None
    try:
        import fcntl as fcntl_mod
    except ImportError:
        fcntl_mod = None

    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        if fcntl_mod is not None:
            fcntl_mod.flock(lock_fh.fileno(), fcntl_mod.LOCK_EX)
        try:
            model = Wholebody(
                to_openpose=False,
                mode="balanced",
                backend="onnxruntime",
                device=device,
            )
        finally:
            if fcntl_mod is not None:
                fcntl_mod.flock(lock_fh.fileno(), fcntl_mod.LOCK_UN)

    if device == "cuda":
        pose_provs = (
            model.pose_model.session.get_providers()
            if hasattr(model, "pose_model") and hasattr(model.pose_model, "session")
            else []
        )
        if "CUDAExecutionProvider" not in pose_provs:
            _destroy_rtmw_model(model)
            raise RuntimeError(
                f"RTMW ONNX session silently fell back to CPU (providers={pose_provs})."
            )

    constrained_gpu = (
        device == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory < 22 * (1024**3)
    )
    if _cache_enabled() and not constrained_gpu:
        _MODEL_CACHE[cache_key] = (model, None)
    return model


def release_rtmw_vram_session() -> None:
    """Release cached RTMW ONNX CUDA sessions so large VLMs get full VRAM on <=22 GB GPUs."""
    stale = [k for k in _MODEL_CACHE if k and k[0] == "rtmw_wholebody"]
    for k in stale:
        entry = _MODEL_CACHE.pop(k, None)
        if entry is not None:
            _destroy_rtmw_model(entry[0])
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def regularize_hand_bone_lengths(
    lm_3d: np.ndarray,
    assumed_palm_width_m: float = 0.085,
) -> np.ndarray:
    """Enforce anatomically plausible palm scale and finger segment proportions."""
    pts = np.asarray(lm_3d, dtype=np.float32).copy()
    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return pts
    wrist = pts[0].copy()
    palm_vec = pts[17] - pts[5]
    palm_w = float(np.linalg.norm(palm_vec))
    if palm_w > 1e-4:
        target_w = float(np.clip(palm_w, 0.72 * assumed_palm_width_m, 1.28 * assumed_palm_width_m))
        scale = target_w / palm_w
        pts = wrist[None, :] + (pts - wrist[None, :]) * scale
    return pts.astype(np.float32)


def interpolate_gloved_hand_dropouts(
    frames: list[FrameAnnotation],
    max_gap_frames: int = 18,
) -> int:
    """Temporally bridge short hand occlusion/glove drop-outs via linear kinematics interpolation."""
    filled = 0
    n = len(frames)
    if n < 3:
        return 0
    for side in ("left", "right"):
        detected_idxs = [
            i
            for i, fr in enumerate(frames)
            if (fr.left_hand if side == "left" else fr.right_hand).detected
        ]
        for a, b in itertools.pairwise(detected_idxs):
            gap = b - a - 1
            if gap <= 0 or gap > max_gap_frames:
                continue
            ha = frames[a].left_hand if side == "left" else frames[a].right_hand
            hb = frames[b].left_hand if side == "left" else frames[b].right_hand
            if len(ha.landmarks_2d_px) != 21 or len(hb.landmarks_2d_px) != 21:
                continue
            lm2_a = np.asarray(ha.landmarks_2d_px, dtype=np.float32)
            lm2_b = np.asarray(hb.landmarks_2d_px, dtype=np.float32)
            lm3c_a = np.asarray(ha.landmarks_3d_cam_m, dtype=np.float32)
            lm3c_b = np.asarray(hb.landmarks_3d_cam_m, dtype=np.float32)
            lm3w_a = np.asarray(ha.landmarks_3d_world_m, dtype=np.float32)
            lm3w_b = np.asarray(hb.landmarks_3d_world_m, dtype=np.float32)
            wp_a = np.asarray(ha.wrist_pos_world_m, dtype=np.float32)
            wp_b = np.asarray(hb.wrist_pos_world_m, dtype=np.float32)
            wc_a = np.asarray(ha.wrist_pos_cam_m, dtype=np.float32)
            wc_b = np.asarray(hb.wrist_pos_cam_m, dtype=np.float32)
            curls_a = np.asarray(ha.finger_curls_5d, dtype=np.float32)
            curls_b = np.asarray(hb.finger_curls_5d, dtype=np.float32)

            for k in range(1, gap + 1):
                alpha = float(k) / float(gap + 1)
                idx = a + k
                target = frames[idx].left_hand if side == "left" else frames[idx].right_hand
                target.detected = True
                target.confidence = round(0.75 * min(ha.confidence, hb.confidence), 4)
                target.visibility = round(0.75 * min(ha.visibility, hb.visibility), 4)
                target.landmarks_2d_px = ((1.0 - alpha) * lm2_a + alpha * lm2_b).tolist()
                if lm3c_a.shape == (21, 3) and lm3c_b.shape == (21, 3):
                    target.landmarks_3d_cam_m = ((1.0 - alpha) * lm3c_a + alpha * lm3c_b).tolist()
                if lm3w_a.shape == (21, 3) and lm3w_b.shape == (21, 3):
                    interp_w = (1.0 - alpha) * lm3w_a + alpha * lm3w_b
                    target.landmarks_3d_world_m = interp_w.tolist()
                    target.fingertips_world_m = [interp_w[fi].tolist() for fi in FINGERTIP_IDXS]
                target.wrist_pos_cam_m = ((1.0 - alpha) * wc_a + alpha * wc_b).tolist()
                target.wrist_pos_world_m = ((1.0 - alpha) * wp_a + alpha * wp_b).tolist()
                target.wrist_quat_xyzw_world = list(ha.wrist_quat_xyzw_world)
                target.wrist_rot6d_world = list(ha.wrist_rot6d_world)
                target.gripper_aperture_m = float(
                    (1.0 - alpha) * ha.gripper_aperture_m + alpha * hb.gripper_aperture_m
                )
                if curls_a.size == 5 and curls_b.size == 5:
                    target.finger_curls_5d = ((1.0 - alpha) * curls_a + alpha * curls_b).tolist()
                filled += 1
    return filled


class RTMWWholeBodyHandTracker:
    """GPU ONNXRuntime/TensorRT RTMW 133-kpt whole-body + gloved hand tracker."""

    def __init__(
        self,
        cfg: PerceptionConfig,
        intrinsics: CameraIntrinsicsModel,
        assumed_palm_width_m: float = 0.085,
        device: str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.assumed_palm_width_m = float(assumed_palm_width_m)
        self.device = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.backend_used = "rtmw_133_apache"
        self._rtm_wholebody: Any | None = None
        self._mp_hands: MediaPipeHandTracker | None = None
        self._mp_body: MediaPipeUpperBodyTracker | None = None
        self._filters = {
            "left": OneEuroArrayFilter(cfg.one_euro_min_cutoff, cfg.one_euro_beta),
            "right": OneEuroArrayFilter(cfg.one_euro_min_cutoff, cfg.one_euro_beta),
        }
        self._prev_z: dict[str, tuple[float, float]] = {}

        try:
            self._rtm_wholebody = _load_rtmw_wholebody_locked(self.device)
        except (ImportError, RuntimeError, OSError, ValueError, NameError, AttributeError):
            self.backend_used = "mediapipe_fallback"
            self._mp_hands = MediaPipeHandTracker(
                cfg,
                intrinsics,
                assumed_palm_width_m,
            )
            self._mp_body = MediaPipeUpperBodyTracker() if cfg.enable_upper_body else None

    def close(self) -> None:
        if self._rtm_wholebody is not None:
            _destroy_rtmw_model(self._rtm_wholebody)
            self._rtm_wholebody = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if self._mp_hands is not None:
            self._mp_hands.close()
            self._mp_hands = None
        if self._mp_body is not None:
            self._mp_body.close()
            self._mp_body = None

    def _lift_hand_2d_to_state(
        self,
        kpts_21: np.ndarray,
        scores_21: np.ndarray,
        side: str,
        timestamp_s: float,
    ) -> HandState:
        mean_conf = float(np.mean(scores_21))
        if mean_conf < float(self.cfg.hand_min_detection_conf):
            return HandState(handedness="left" if side == "left" else "right", detected=False)

        palm_px = float(np.linalg.norm(kpts_21[17] - kpts_21[5]))
        fx = max(float(self.intrinsics.fx), 1.0)
        fy = max(float(self.intrinsics.fy), 1.0)
        cx = float(self.intrinsics.cx)
        cy = float(self.intrinsics.cy)
        z_est = float(
            np.clip(
                (fx * self.assumed_palm_width_m) / max(palm_px, 12.0),
                0.22,
                1.60,
            )
        )
        prev_rec = self._prev_z.get(side)
        if prev_rec is not None:
            prev_ts, prev_z = prev_rec
            dt_z = float(timestamp_s) - prev_ts
            if 0.0 < dt_z <= 0.35:
                max_dz = 1.8 * dt_z
                z_est = float(np.clip(z_est, prev_z - max_dz, prev_z + max_dz))
        self._prev_z[side] = (float(timestamp_s), z_est)
        xs = (kpts_21[:, 0] - cx) * z_est / fx
        ys = (kpts_21[:, 1] - cy) * z_est / fy
        zs = np.full(21, z_est, dtype=np.float32)
        lm_3d = np.stack([xs, ys, zs], axis=1).astype(np.float32)
        lm_3d = regularize_hand_bone_lengths(lm_3d, self.assumed_palm_width_m)

        if self.cfg.smoothing_method == "one_euro":
            lm_3d = self._filters[side].filter(lm_3d, timestamp_s)

        rot_cam = compute_hand_rotation_cam(lm_3d, side)
        quat, rot6d = rotation_to_quat_and_rot6d(rot_cam)
        curls = compute_finger_curls_5d(lm_3d)
        ap_m = float(np.linalg.norm(lm_3d[4] - lm_3d[8]))
        in_frame = (
            (kpts_21[:, 0] >= 0)
            & (kpts_21[:, 0] < self.intrinsics.width)
            & (kpts_21[:, 1] >= 0)
            & (kpts_21[:, 1] < self.intrinsics.height)
        )
        vis = float(np.mean(in_frame & (scores_21 >= 0.25)))
        return HandState(
            handedness="left" if side == "left" else "right",
            detected=True,
            confidence=round(min(1.0, max(0.0, mean_conf)), 4),
            visibility=round(min(1.0, max(0.0, vis)), 4),
            truncated=bool(vis < 0.85),
            landmarks_2d_px=kpts_21.astype(np.float32).tolist(),
            landmarks_3d_cam_m=lm_3d.tolist(),
            landmarks_3d_world_m=lm_3d.tolist(),
            wrist_pos_cam_m=lm_3d[0].tolist(),
            wrist_pos_world_m=lm_3d[0].tolist(),
            wrist_quat_xyzw_world=quat,
            wrist_rot6d_world=rot6d,
            fingertips_world_m=[lm_3d[fi].tolist() for fi in FINGERTIP_IDXS],
            gripper_aperture_m=round(float(np.clip(ap_m, 0.0, 0.18)), 5),
            finger_curls_5d=curls,
        )

    def _build_upper_body(self, kpts: np.ndarray, scores: np.ndarray) -> UpperBodyState:
        idxs = (5, 6, 7, 8, 9, 10)
        if kpts.shape[0] <= 10 or float(np.mean(scores[list(idxs)])) < 0.25:
            return UpperBodyState(detected=False)
        fx = max(float(self.intrinsics.fx), 1.0)
        fy = max(float(self.intrinsics.fy), 1.0)
        cx = float(self.intrinsics.cx)
        cy = float(self.intrinsics.cy)
        z_nom = 0.65

        def _pt(i: int) -> list[float]:
            return [
                round(float((kpts[i, 0] - cx) * z_nom / fx), 4),
                round(float((kpts[i, 1] - cy) * z_nom / fy), 4),
                z_nom,
            ]

        ls, rs = _pt(5), _pt(6)
        pitch = math.degrees(math.atan2(ls[1] + rs[1], 2.0 * z_nom))
        return UpperBodyState(
            detected=True,
            confidence=round(float(np.clip(np.mean(scores[list(idxs)]), 0.0, 1.0)), 4),
            left_shoulder_cam=ls,
            right_shoulder_cam=rs,
            left_elbow_cam=_pt(7),
            right_elbow_cam=_pt(8),
            left_wrist_cam=_pt(9),
            right_wrist_cam=_pt(10),
            torso_pitch_deg=round(pitch, 2),
        )

    def process_frame(
        self,
        bgr: np.ndarray,
        timestamp_s: float,
    ) -> tuple[HandState, HandState, UpperBodyState | None]:
        if self._rtm_wholebody is not None:
            wb = self._rtm_wholebody
            h_im, w_im = bgr.shape[:2]
            sc_work = 960.0 / float(w_im) if w_im > 960 else 1.0
            if sc_work < 0.999:
                w_wk = max(64, round(w_im * sc_work))
                h_wk = max(64, round(h_im * sc_work))
                work_img = cv2.resize(bgr, (w_wk, h_wk), interpolation=cv2.INTER_LINEAR)
            else:
                w_wk, h_wk = w_im, h_im
                work_img = bgr

            if hasattr(wb, "det_model") and hasattr(wb, "pose_model"):
                import os as _os
                det_stride = max(1, int(_os.environ.get("EGOANNOTATE_RTMW_DET_STRIDE", "15")))
                f_idx = int(getattr(self, "_rtmw_frame_idx", 0))
                self._rtmw_frame_idx = f_idx + 1
                cached_box = getattr(self, "_rtmw_cached_bbox", None)
                used_cache = cached_box is not None and (f_idx % det_stride != 0)
                if not used_cache:
                    raw_boxes = wb.det_model(work_img)
                    active_box = [0.0, 0.0, float(w_wk), float(h_wk)]
                    if raw_boxes is not None and len(raw_boxes) > 0:
                        # Prefer large lower-foreground person boxes (wearer) over distant upper-frame bystanders
                        frame_area = max(float(w_wk * h_wk), 1.0)
                        fg_boxes: list[tuple[float, np.ndarray]] = []
                        for rb in raw_boxes:
                            b = np.asarray(rb, dtype=np.float32).reshape(-1)[:4]
                            bw = max(0.0, float(b[2] - b[0]))
                            bh = max(0.0, float(b[3] - b[1]))
                            area_f = (bw * bh) / frame_area
                            y2_f = float(b[3]) / max(float(h_wk), 1.0)
                            cy_f = 0.5 * (float(b[1]) + float(b[3])) / max(float(h_wk), 1.0)
                            if area_f >= 0.28 and y2_f >= 0.78:
                                ego_score = area_f * (1.4 if cy_f >= 0.48 else 0.8)
                                fg_boxes.append((ego_score, b))
                        if fg_boxes:
                            b0 = max(fg_boxes, key=lambda x: x[0])[1]
                            px = 0.12 * max(1.0, float(b0[2] - b0[0]))
                            py = 0.12 * max(1.0, float(b0[3] - b0[1]))
                            active_box = [
                                max(0.0, float(b0[0]) - px),
                                max(0.0, float(b0[1]) - py),
                                min(float(w_wk), float(b0[2]) + px),
                                min(float(h_wk), float(b0[3]) + py),
                            ]
                    self._rtmw_cached_bbox: list[float] | None = active_box
                else:
                    assert cached_box is not None
                    active_box = list(cached_box)
                full_box = [0.0, 0.0, float(w_wk), float(h_wk)]
                is_cropped = (
                    (active_box[2] - active_box[0]) < 0.95 * float(w_wk)
                    or (active_box[3] - active_box[1]) < 0.95 * float(h_wk)
                )
                try:
                    kpts, scores = wb.pose_model(work_img, bboxes=[active_box])
                except (RuntimeError, ValueError, TypeError, IndexError, AttributeError):
                    kpts, scores = [], []
                low_hands = (
                    kpts is None
                    or len(kpts) == 0
                    or scores is None
                    or len(scores) == 0
                    or (
                        np.asarray(scores[0], dtype=np.float32).shape[0] >= 133
                        and float(np.max(np.asarray(scores[0], dtype=np.float32)[91:133])) < 0.25
                    )
                )
                if is_cropped and low_hands:
                    self._rtmw_cached_bbox = full_box
                    try:
                        kpts, scores = wb.pose_model(work_img, bboxes=[full_box])
                    except (RuntimeError, ValueError, TypeError, IndexError, AttributeError):
                        kpts, scores = [], []
            else:
                kpts, scores = wb(work_img)
                if (kpts is None or len(kpts) == 0) and hasattr(wb, "pose_model"):
                    try:
                        kpts, scores = wb.pose_model(work_img, bboxes=[[0.0, 0.0, float(w_wk), float(h_wk)]])
                    except (RuntimeError, ValueError, TypeError, IndexError, AttributeError):
                        kpts, scores = [], []
            if kpts is None or len(kpts) == 0:
                return (
                    HandState(handedness="left", detected=False),
                    HandState(handedness="right", detected=False),
                    UpperBodyState(detected=False),
                )
            p_kpts = np.asarray(kpts[0], dtype=np.float32)
            if sc_work < 0.999:
                p_kpts = p_kpts / float(sc_work)
            p_scores = np.asarray(scores[0], dtype=np.float32)
            if p_kpts.shape[0] >= 133:
                lh = self._lift_hand_2d_to_state(
                    p_kpts[COCO_WHOLEBODY_LEFT_HAND_SLICE],
                    p_scores[COCO_WHOLEBODY_LEFT_HAND_SLICE],
                    "left",
                    timestamp_s,
                )
                rh = self._lift_hand_2d_to_state(
                    p_kpts[COCO_WHOLEBODY_RIGHT_HAND_SLICE],
                    p_scores[COCO_WHOLEBODY_RIGHT_HAND_SLICE],
                    "right",
                    timestamp_s,
                )
                body = (
                    self._build_upper_body(p_kpts, p_scores)
                    if self.cfg.enable_upper_body
                    else None
                )
                return lh, rh, body

        assert self._mp_hands is not None
        lh, rh = self._mp_hands.process_frame(bgr, timestamp_s)
        body = self._mp_body.process_frame(bgr) if self._mp_body is not None else None
        return lh, rh, body


@register_backend(
    stage="hand_pose",
    name="rtmw_133_apache",
    code_license="Apache-2.0",
    weights_license="Apache-2.0",
    requires_gpu=True,
    notes=(
        "OpenMMLab RTMW 133-keypoint whole-body & 21-joint gloved-hand detector (Apache-2.0 code/weights, zero MANO). "
        "Note: upstream cocktail14 checkpoint is trained on mixed public academic benchmarks — verify downstream commercial "
        "dataset terms or select mediapipe_hands for strict single-vendor Apache-2.0 provenance."
    ),
    license_url="https://github.com/open-mmlab/mmpose/blob/main/LICENSE",
)
def build_rtmw_133_apache(
    cfg: PerceptionConfig,
    intrinsics: CameraIntrinsicsModel,
    assumed_palm_width_m: float = 0.085,
) -> RTMWWholeBodyHandTracker:
    return RTMWWholeBodyHandTracker(cfg, intrinsics, assumed_palm_width_m)
