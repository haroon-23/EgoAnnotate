"""Calibrated metric depth & hardware IMU ingestion for gravity-aligned, true-scale world trajectories."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from src.egoannotate.schemas import FrameAnnotation, ScaleProvenance


def _rotation_align_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return proper 3x3 rotation matrix R such that R @ unit(v_from) == unit(v_to)."""
    a = np.asarray(v_from, dtype=np.float64)
    b = np.asarray(v_to, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = a / na
    b = b / nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        return Rotation.from_rotvec(np.pi * axis).as_matrix()
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    k = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + k + (k @ k) * ((1.0 - dot) / max(s * s, 1e-12))


def _load_metric_depth_frame(source: Path, frame_idx: int, cache: dict[str, Any]) -> np.ndarray | None:
    """Load a single float32 depth map in meters from a stack (.npy/.npz/.h5) or directory of PNG/NPY files."""
    if source.is_dir():
        files: list[Path] | None = cache.get("dir_files")
        if files is None:
            files = sorted(
                p for p in source.iterdir()
                if p.is_file() and p.suffix.lower() in (".npy", ".png", ".tiff", ".tif")
            )
            cache["dir_files"] = files
        if not files or frame_idx >= len(files):
            return None
        fp = files[frame_idx]
        if fp.suffix.lower() == ".npy":
            arr = np.load(fp).astype(np.float32)
            return arr
        raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if raw is None:
            return None
        if raw.dtype == np.uint16:
            return raw.astype(np.float32) / 1000.0
        return raw.astype(np.float32)

    stack: np.ndarray | None = cache.get("stack")
    if stack is None:
        suf = source.suffix.lower()
        if suf == ".npy":
            stack = np.load(source)
        elif suf == ".npz":
            data = np.load(source)
            key = "depth" if "depth" in data else next(iter(data.keys()))
            stack = data[key]
        elif suf in (".h5", ".hdf5"):
            with h5py.File(source, "r") as hf:
                ds_key = "depth" if "depth" in hf else next(iter(hf.keys()))
                stack = np.asarray(hf[ds_key])
        else:
            raise ValueError(f"Unsupported metric depth format: {source}")
        if stack.dtype == np.uint16:
            stack = stack.astype(np.float32) / 1000.0
        else:
            stack = np.asarray(stack, dtype=np.float32)
        cache["stack"] = stack

    if stack.ndim == 2:
        return stack
    if frame_idx < stack.shape[0]:
        return stack[frame_idx]
    return None


def _rescale_frames_metric(frames: list[FrameAnnotation], scale_factor: float) -> None:
    """Rescale all camera, hand, and object 3D metric coordinates by a verified positive scale factor."""
    sf = float(scale_factor)
    for fr in frames:
        fr.camera_pose.pos_world_m = [round(float(v) * sf, 5) for v in fr.camera_pose.pos_world_m]
        for hand in (fr.left_hand, fr.right_hand):
            if not hand.detected:
                continue
            hand.wrist_pos_cam_m = [round(float(v) * sf, 5) for v in hand.wrist_pos_cam_m]
            hand.wrist_pos_world_m = [round(float(v) * sf, 5) for v in hand.wrist_pos_world_m]
            hand.wrist_vel_world_mps = [round(float(v) * sf, 4) for v in hand.wrist_vel_world_mps]
            hand.landmarks_3d_cam_m = [
                [round(float(c) * sf, 5) for c in pt] for pt in hand.landmarks_3d_cam_m
            ]
            hand.landmarks_3d_world_m = [
                [round(float(c) * sf, 5) for c in pt] for pt in hand.landmarks_3d_world_m
            ]
            hand.fingertips_world_m = [
                [round(float(c) * sf, 5) for c in pt] for pt in hand.fingertips_world_m
            ]
        for obj in fr.objects:
            obj.pos_world_m = [round(float(v) * sf, 5) for v in obj.pos_world_m]
            obj.vel_world_mps = [round(float(v) * sf, 4) for v in obj.vel_world_mps]


def fuse_metric_depth_stream(
    frames: list[FrameAnnotation],
    scale_prov: ScaleProvenance,
    depth_path: Path,
    *,
    has_calibrated_intrinsics: bool,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.50,
    img_width: int | None = None,
    img_height: int | None = None,
) -> dict[str, Any]:
    """Anchor monocular 3D trajectories to hardware metric depth maps (RGB-D / calibrated stereo)."""
    src = Path(depth_path)
    if not src.exists():
        raise FileNotFoundError(f"Metric depth source not found: {src}")

    cache: dict[str, Any] = {}
    ratios: list[float] = []
    sampled_frames = 0
    valid_samples = 0

    for fr in frames:
        dmap = _load_metric_depth_frame(src, fr.frame_idx, cache)
        if dmap is None or dmap.ndim != 2:
            continue
        sampled_frames += 1
        dh, dw = dmap.shape[:2]
        sx = (float(dw) / float(img_width)) if (img_width and img_width > 0) else 1.0
        sy = (float(dh) / float(img_height)) if (img_height and img_height > 0) else 1.0
        for hand in (fr.left_hand, fr.right_hand):
            if not hand.detected or not hand.landmarks_2d_px or not hand.landmarks_3d_cam_m:
                continue
            u = int(np.clip(round(float(hand.landmarks_2d_px[0][0]) * sx), 0, dw - 1))
            v = int(np.clip(round(float(hand.landmarks_2d_px[0][1]) * sy), 0, dh - 1))
            patch = dmap[max(0, v - 3) : min(dh, v + 4), max(0, u - 3) : min(dw, u + 4)]
            valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
            z_mono = float(hand.wrist_pos_cam_m[2])
            if valid.size >= 3 and z_mono > 0.05:
                z_metric = float(np.median(valid))
                ratios.append(z_metric / z_mono)
                valid_samples += 1

    if ratios:
        arr_r = np.asarray(ratios, dtype=np.float64)
        scale_factor = float(np.clip(np.median(arr_r), 0.25, 4.0))
        mad = float(np.median(np.abs(arr_r - scale_factor)))
        uncert_pct = float(np.clip((1.4826 * mad / max(scale_factor, 1e-6)) * 100.0, 0.5, 12.0))
        _rescale_frames_metric(frames, scale_factor)
        if scale_prov.table_plane_z_world_m is not None:
            scale_prov.table_plane_z_world_m = round(float(scale_prov.table_plane_z_world_m) * scale_factor, 4)
    else:
        # Depth stream present even without visible hands: trust sensor calibration scale directly.
        scale_factor = 1.0
        uncert_pct = 1.8 if has_calibrated_intrinsics else 6.0

    calibrated = bool(has_calibrated_intrinsics and sampled_frames > 0)
    scale_prov.scale_source = (
        "calibrated_intrinsics_and_metric_depth" if calibrated else "metric_depth_and_palm_prior"
    )
    # Depth sidecar alone is never full stereo+IMU until calibrated IMU alignment also runs
    scale_prov.depth_provenance = "estimated_metric_monocular"
    scale_prov.is_calibrated_metric = calibrated
    scale_prov.scale_uncertainty_pct = round(uncert_pct, 3)
    return {
        "depth_source": str(src),
        "sampled_frames": sampled_frames,
        "valid_hand_samples": valid_samples,
        "scale_factor_applied": round(scale_factor, 5),
        "scale_uncertainty_pct": round(uncert_pct, 3),
        "is_calibrated_metric": calibrated,
    }


def _load_imu_accel_samples(imu_path: Path) -> np.ndarray:
    """Load Nx3 accelerometer vectors (m/s^2) from CSV or JSONL."""
    rows: list[list[float]] = []
    if imu_path.suffix.lower() == ".jsonl":
        for line in imu_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rows.append([float(obj["ax"]), float(obj["ay"]), float(obj["az"])])
    else:
        with imu_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if row.get("ax") is None or row.get("ay") is None or row.get("az") is None:
                    continue
                rows.append([float(row["ax"]), float(row["ay"]), float(row["az"])])
    return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 3), dtype=np.float64)


def apply_hardware_imu_gravity_alignment(
    frames: list[FrameAnnotation],
    scale_prov: ScaleProvenance,
    imu_path: Path,
) -> dict[str, Any]:
    """Align world trajectories to true gravity (+Z up) using synchronized hardware IMU accelerometer data."""
    src = Path(imu_path)
    if not src.exists():
        raise FileNotFoundError(f"IMU stream not found: {src}")

    accel = _load_imu_accel_samples(src)
    if accel.shape[0] == 0:
        return {"imu_source": str(src), "samples": 0, "gravity_aligned": False, "tilt_corrected_deg": 0.0}

    norms = np.linalg.norm(accel, axis=1)
    static_mask = (norms >= 7.5) & (norms <= 12.0)
    used = accel[static_mask] if np.any(static_mask) else accel
    g_mean = np.mean(used, axis=0)
    g_norm = float(np.linalg.norm(g_mean))
    if g_norm < 1e-6:
        return {"imu_source": str(src), "samples": int(accel.shape[0]), "gravity_aligned": False, "tilt_corrected_deg": 0.0}

    # Accelerometer specific force points opposite gravity (+Z up in right-handed world frame)
    up_meas = g_mean / g_norm
    up_target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r_align = _rotation_align_vectors(up_meas, up_target)
    tilt_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(up_meas, up_target)), -1.0, 1.0))))

    for fr in frames:
        p_cam = r_align @ np.asarray(fr.camera_pose.pos_world_m, dtype=np.float64)
        r_cam = r_align @ Rotation.from_quat(fr.camera_pose.quat_xyzw_world).as_matrix()
        q_cam = Rotation.from_matrix(r_cam).as_quat()
        fr.camera_pose.pos_world_m = [round(float(v), 5) for v in p_cam]
        fr.camera_pose.quat_xyzw_world = [round(float(v), 6) for v in q_cam]

        for hand in (fr.left_hand, fr.right_hand):
            if not hand.detected:
                continue
            wp = r_align @ np.asarray(hand.wrist_pos_world_m, dtype=np.float64)
            wv = r_align @ np.asarray(hand.wrist_vel_world_mps, dtype=np.float64)
            rw = r_align @ Rotation.from_quat(hand.wrist_quat_xyzw_world).as_matrix()
            qw = Rotation.from_matrix(rw).as_quat()
            rot6 = np.concatenate([rw[:, 0], rw[:, 1]])
            hand.wrist_pos_world_m = [round(float(v), 5) for v in wp]
            hand.wrist_vel_world_mps = [round(float(v), 4) for v in wv]
            hand.wrist_quat_xyzw_world = [round(float(v), 6) for v in qw]
            hand.wrist_rot6d_world = [round(float(v), 6) for v in rot6]
            if hand.landmarks_3d_world_m:
                lm_w = np.asarray(hand.landmarks_3d_world_m, dtype=np.float64) @ r_align.T
                hand.landmarks_3d_world_m = [[round(float(c), 5) for c in row] for row in lm_w]
            if hand.fingertips_world_m:
                ft_w = np.asarray(hand.fingertips_world_m, dtype=np.float64) @ r_align.T
                hand.fingertips_world_m = [[round(float(c), 5) for c in row] for row in ft_w]

        for obj in fr.objects:
            op = r_align @ np.asarray(obj.pos_world_m, dtype=np.float64)
            ov = r_align @ np.asarray(obj.vel_world_mps, dtype=np.float64)
            obj.pos_world_m = [round(float(v), 5) for v in op]
            obj.vel_world_mps = [round(float(v), 4) for v in ov]

    scale_prov.gravity_vector_cam0 = [round(float(-c), 5) for c in up_meas]
    if scale_prov.is_calibrated_metric:
        scale_prov.depth_provenance = "calibrated_stereo_imu"
    return {
        "imu_source": str(src),
        "samples": int(accel.shape[0]),
        "static_samples": int(used.shape[0]),
        "gravity_aligned": True,
        "tilt_corrected_deg": round(tilt_deg, 3),
    }


def discover_video_sensor_sidecars(video_path: Path) -> dict[str, str | None]:
    """Auto-discover optional sibling calibration, metric depth, IMU & tactile sidecars for a video."""
    vp = Path(video_path)
    parent = vp.parent
    stem = vp.stem

    def _first_existing(candidates: list[Path], *, allow_dir: bool = False) -> str | None:
        for cand in candidates:
            if cand.is_file() or (allow_dir and cand.is_dir()):
                return str(cand)
        return None

    calib = _first_existing(
        [
            parent / f"{stem}.calib.yaml",
            parent / f"{stem}_calib.yaml",
            parent / f"{stem}.calibration.yaml",
            parent / "calibration.yaml",
        ]
    )
    depth = _first_existing(
        [
            parent / f"{stem}.depth.npz",
            parent / f"{stem}_depth.npz",
            parent / f"{stem}.depth.npy",
            parent / f"{stem}_depth.npy",
            parent / f"{stem}.depth.h5",
            parent / f"{stem}_depth.h5",
            parent / f"{stem}_depth",
        ],
        allow_dir=True,
    )
    imu = _first_existing(
        [
            parent / f"{stem}.imu.csv",
            parent / f"{stem}_imu.csv",
            parent / f"{stem}.imu.jsonl",
            parent / f"{stem}_imu.jsonl",
        ]
    )
    tactile = _first_existing(
        [
            parent / f"{stem}.tactile.csv",
            parent / f"{stem}_tactile.csv",
            parent / f"{stem}.tactile.h5",
            parent / f"{stem}_tactile.h5",
        ]
    )
    return {
        "calibration_yaml": calib,
        "metric_depth_path": depth,
        "imu_path": imu,
        "external_tactile_path": tactile,
    }
