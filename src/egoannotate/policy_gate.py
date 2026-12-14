"""Layer 7 automated policy-readiness gate: schema, sync, finite-diff, privacy & smoke training."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.egoannotate.groot_bridge import validate_groot_modality_json
from src.egoannotate.policy_train_v3 import run_policy_training_smoke
from src.egoannotate.video_io import probe_packet_pts_jitter


def _check_mp4_visual_integrity(mp4_path: Path, sample_count: int = 8) -> dict[str, Any]:
    """Decode evenly spaced frames from an exported MP4 to catch black/corrupt or frozen streams."""
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return {"readable": False, "sampled": 0, "black_frames": 0, "frozen_stream": False}
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idxs = np.linspace(0, max(total - 1, 0), min(max(total, 1), sample_count), dtype=int)
    grays: list[np.ndarray] = []
    black = 0
    try:
        for fi in sorted(set(int(x) for x in idxs)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            if not ok or bgr is None or bgr.size == 0:
                continue
            g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
            if float(np.mean(g)) < 2.0 and float(np.std(g)) < 1.5:
                black += 1
            grays.append(g)
    finally:
        cap.release()
    frozen = False
    if len(grays) >= 4:
        diffs = [float(np.mean(np.abs(grays[i].astype(np.float32) - grays[i - 1].astype(np.float32)))) for i in range(1, len(grays))]
        frozen = bool(max(diffs) < 0.05)
    return {"readable": len(grays) > 0, "sampled": len(grays), "black_frames": black, "frozen_stream": frozen}



def _pg_col_to_np(col: pa.ChunkedArray | pa.Array, dtype: Any) -> np.ndarray:
    arr_pa = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n = len(arr_pa)
    if n == 0:
        return np.empty((0,), dtype=dtype)
    if pa.types.is_list(arr_pa.type) or pa.types.is_large_list(arr_pa.type):
        try:
            offs = arr_pa.offsets.to_numpy(zero_copy_only=False)
            if offs.size == n + 1 and int(offs[0]) == 0:
                widths = np.diff(offs)
                if widths.size > 0 and int(widths[0]) > 0 and bool(np.all(widths == widths[0])):
                    vals = arr_pa.values.to_numpy(zero_copy_only=False)
                    if int(offs[-1]) == len(vals):
                        return np.asarray(vals.reshape(n, int(widths[0])), dtype=dtype)
        except (ValueError, TypeError, pa.ArrowInvalid):
            pass
    elif not pa.types.is_nested(arr_pa.type):
        try:
            return np.asarray(arr_pa.to_numpy(zero_copy_only=False), dtype=dtype)
        except (ValueError, TypeError, pa.ArrowInvalid):
            pass
    return np.asarray(arr_pa.to_pylist(), dtype=dtype)


def _probe_mp4_stream(mp4_path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not mp4_path.exists():
        return {"exists": mp4_path.exists(), "has_audio": False, "nb_frames": None}
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_streams",
        "-of",
        "json",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return {"exists": True, "has_audio": False, "nb_frames": None}
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams", [])
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    nb = None
    if v_streams:
        raw_nb = v_streams[0].get("nb_frames")
        if raw_nb and str(raw_nb).isdigit():
            nb = int(raw_nb)
    return {
        "exists": True,
        "has_audio": len(a_streams) > 0,
        "nb_frames": nb,
    }


def validate_lerobot_v3_dataset(
    lerobot_dir: Path,
    *,
    run_smoke_train: bool = True,
    smoke_epochs: int = 4,
    sync_tol_s: float = 1e-5,
) -> dict[str, Any]:
    """Run all Layer 7 policy-readiness checks on a single- or multi-episode LeRobot v3.0 dataset."""
    root = Path(lerobot_dir)
    meta_dir = root / "meta"
    errors: list[str] = []

    required_meta = [
        meta_dir / "info.json",
        meta_dir / "stats.json",
        meta_dir / "tasks.parquet",
        meta_dir / "subtasks.parquet",
        meta_dir / "episodes" / "chunk-000" / "file-000.parquet",
    ]
    for req in required_meta:
        if not req.exists():
            errors.append(f"missing_meta:{req.relative_to(root)}")

    if errors:
        return {"passed": False, "errors": errors}

    info = json.loads((meta_dir / "info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps", 30.0))
    expected_dt = 1.0 / max(fps, 1.0)

    parquet_files = sorted((root / "data").rglob("*.parquet"))
    if not parquet_files:
        errors.append("no_data_parquet_shards")
        return {"passed": False, "errors": errors}

    total_rows = 0
    max_ts_jitter = 0.0
    max_fd_err = 0.0
    nan_columns: list[str] = []

    for pf in parquet_files:
        table = pq.read_table(pf)
        total_rows += table.num_rows
        for col_name in (
            "observation.state",
            "action",
            "action.canonical_delta",
            "action.chunk_relative_se3",
            "observation.tactile",
            "observation.camera_pose_world",
            "timestamp",
        ):
            if col_name not in table.column_names:
                continue
            arr = _pg_col_to_np(table[col_name], np.float64)
            if not np.all(np.isfinite(arr)):
                nan_columns.append(col_name)

        ep_ids = _pg_col_to_np(table["episode_index"], np.int64)
        ts_all = _pg_col_to_np(table["timestamp"], np.float64)
        state_all = _pg_col_to_np(table["observation.state"], np.float32)
        act_all = _pg_col_to_np(table["action"], np.float32)

        for ep in np.unique(ep_ids):
            mask = ep_ids == ep
            ts = ts_all[mask]
            if ts.size >= 2:
                dts = np.diff(ts)
                if not bool(np.all(dts > 0.0)):
                    errors.append(f"non_monotonic_timestamps:ep_{ep}")
                jitter = float(np.max(np.abs(dts - expected_dt)))
                max_ts_jitter = max(max_ts_jitter, jitter)
                if jitter > max(sync_tol_s, 1e-4):
                    errors.append(f"timestamp_jitter_exceeded:ep_{ep}:{jitter:.6f}s")

            st = state_all[mask]
            ac = act_all[mask]
            if st.shape[0] >= 2 and ac.shape == st.shape:
                fd_err = float(np.mean(np.abs(ac[:-1] - (st[1:] - st[:-1]))))
                max_fd_err = max(max_fd_err, fd_err)
                if fd_err > 1e-3:
                    errors.append(f"action_state_finite_diff_mismatch:ep_{ep}:{fd_err:.5f}")

    if nan_columns:
        errors.append(f"non_finite_values:{sorted(set(nan_columns))}")

    video_files = sorted((root / "videos").rglob("*.mp4"))
    frames_by_camera: dict[str, int] = {}
    files_by_camera: dict[str, int] = {}
    audio_detected = False
    max_mp4_pts_jitter = 0.0
    mp4_monotonic_all = True
    visual_black_frames = 0
    visual_unreadable = 0
    for vf in video_files:
        rel_parts = vf.relative_to(root / "videos").parts
        cam_key = rel_parts[0] if len(rel_parts) >= 2 else "default"
        files_by_camera[cam_key] = files_by_camera.get(cam_key, 0) + 1
        probe = _probe_mp4_stream(vf)
        if probe["has_audio"]:
            audio_detected = True
        if probe["nb_frames"] is not None:
            frames_by_camera[cam_key] = frames_by_camera.get(cam_key, 0) + int(probe["nb_frames"])
        pts_info = probe_packet_pts_jitter(vf, max_packets=300)
        if pts_info.get("available"):
            max_mp4_pts_jitter = max(max_mp4_pts_jitter, float(pts_info.get("max_jitter_s", 0.0)))
            if not bool(pts_info.get("monotonic", True)):
                mp4_monotonic_all = False
                errors.append(f"non_monotonic_mp4_packet_pts:{vf.name}")
        vis = _check_mp4_visual_integrity(vf, sample_count=6)
        if not vis["readable"]:
            visual_unreadable += 1
            errors.append(f"unreadable_mp4_frames:{vf.name}")
        visual_black_frames += int(vis["black_frames"])
        if vis["sampled"] > 0 and vis["black_frames"] == vis["sampled"]:
            errors.append(f"all_black_video_stream:{vf.name}")

    if audio_detected:
        errors.append("audio_stream_present_in_sanitized_mp4")
    primary_cam = "observation.images.ego" if "observation.images.ego" in frames_by_camera else (next(iter(sorted(frames_by_camera)), ""))
    total_video_frames = int(frames_by_camera.get(primary_cam, 0)) if primary_cam else 0
    for cam_k, cam_fr in sorted(frames_by_camera.items()):
        if cam_fr > 0 and abs(cam_fr - total_rows) > max(3, files_by_camera.get(cam_k, 1) * 2):
            errors.append(f"video_parquet_frame_mismatch:{cam_k}:video={cam_fr},parquet={total_rows}")

    smoke_report: dict[str, Any] | None = None
    if run_smoke_train and total_rows >= 10:
        smoke_report = run_policy_training_smoke(root, epochs=smoke_epochs)
        if not smoke_report.get("finite_predictions", False):
            errors.append("policy_smoke_non_finite_predictions")

    groot_mod = validate_groot_modality_json(root) if (meta_dir / "modality.json").exists() else None
    if groot_mod is not None and not groot_mod["passed"]:
        errors.extend(f"groot_modality:{e}" for e in groot_mod["errors"])

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "total_rows": total_rows,
        "total_video_frames": total_video_frames,
        "max_timestamp_jitter_s": round(max_ts_jitter, 8),
        "max_mp4_packet_pts_jitter_s": round(max_mp4_pts_jitter, 6),
        "mp4_packet_monotonic": mp4_monotonic_all,
        "visual_black_frames_sampled": visual_black_frames,
        "visual_unreadable_videos": visual_unreadable,
        "max_action_state_fd_err": round(max_fd_err, 6),
        "audio_stripped": not audio_detected,
        "groot_modality_validation": groot_mod,
        "has_relative_stats": (meta_dir / "relative_stats.json").exists(),
        "policy_smoke": smoke_report,
    }
