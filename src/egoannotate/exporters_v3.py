"""Multi-format exporters: LeRobot v3.0 (+GR00T modality), RLDS, HDF5, Parquet+JSON, MCAP & dataset_card."""

from __future__ import annotations

import importlib
import json
import struct
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.egoannotate.config import PipelineConfig
from src.egoannotate.gate_artifacts import ACTION_30_NAMES, STATE_30_NAMES
from src.egoannotate.privacy_v3 import export_sanitized_mp4
from src.egoannotate.registry import REGISTRY
from src.egoannotate.retargeting_v3 import EmbodimentTrajectory
from src.egoannotate.robot_contracts import (
    CANONICAL_DELTA_ACTION_NAMES,
    CHUNK_RELATIVE_SE3_ACTION_NAMES,
    compute_chunk_relative_se3_actions,
)
from src.egoannotate.schemas import EpisodeIR

_MCAP_MAGIC = b"\x89MCAP0\r\n"


def _build_embodiment_agnostic_arrays(ir: EpisodeIR) -> dict[str, np.ndarray]:
    """Pack 30D world & ego_gravity states, 30D delta action, 16D/18D SE(3) chunks, 18D tactile, 7D cam pose & activity masks."""
    import math as _math

    from scipy.spatial.transform import Rotation as _Rot

    n = len(ir.frames)
    state = np.zeros((n, 30), dtype=np.float32)
    state_ego_gravity = np.zeros((n, 30), dtype=np.float32)
    canonical_delta = np.zeros((n, 16), dtype=np.float32)
    tactile = np.zeros((n, 18), dtype=np.float32)
    cam_pose = np.zeros((n, 7), dtype=np.float32)
    hand_valid = np.zeros((n, 2), dtype=np.int64)
    proprio_valid = np.zeros(n, dtype=np.bool_)
    is_manip_active = np.zeros(n, dtype=np.bool_)
    timestamps = np.zeros(n, dtype=np.float64)

    active_seg_frames: set[int] = set()
    for seg in ir.segments:
        if str(seg.verb).lower() != "idle" and str(seg.manipulation_phase).lower() != "idle":
            for fi_s in range(max(0, seg.start_frame), min(n, seg.end_frame + 1)):
                active_seg_frames.add(fi_s)

    for i, fr in enumerate(ir.frames):
        timestamps[i] = float(fr.timestamp_s)
        cam_pose[i, :3] = fr.camera_pose.pos_world_m
        cam_pose[i, 3:7] = fr.camera_pose.quat_xyzw_world

        lh, rh = fr.left_hand, fr.right_hand
        hand_valid[i, 0] = 1 if lh.detected else 0
        hand_valid[i, 1] = 1 if rh.detected else 0
        proprio_valid[i] = bool(fr.proprio_valid)

        state[i, 0:3] = lh.wrist_pos_world_m
        state[i, 3:9] = lh.wrist_rot6d_world
        state[i, 9:14] = lh.finger_curls_5d
        state[i, 14] = lh.gripper_aperture_m

        state[i, 15:18] = rh.wrist_pos_world_m
        state[i, 18:24] = rh.wrist_rot6d_world
        state[i, 24:29] = rh.finger_curls_5d
        state[i, 29] = rh.gripper_aperture_m

        # True head-yaw-decoupled, gravity-aligned ego frame (invariant to camera walking/panning)
        r_wc = _Rot.from_quat(fr.camera_pose.quat_xyzw_world).as_matrix()
        fwd_w = r_wc @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        yaw = _math.atan2(float(fwd_w[1]), float(fwd_w[0])) if _math.hypot(float(fwd_w[0]), float(fwd_w[1])) > 1e-5 else 0.0
        r_ego_w = _Rot.from_euler("z", -yaw).as_matrix()
        t_wc = np.asarray(fr.camera_pose.pos_world_m, dtype=np.float64)
        for off, hd in ((0, lh), (15, rh)):
            if not hd.detected:
                continue
            p_ego = r_ego_w @ (np.asarray(hd.wrist_pos_world_m, dtype=np.float64) - t_wc)
            c1 = r_ego_w @ np.asarray(hd.wrist_rot6d_world[:3], dtype=np.float64)
            c2 = r_ego_w @ np.asarray(hd.wrist_rot6d_world[3:6], dtype=np.float64)
            state_ego_gravity[i, off : off + 3] = p_ego.astype(np.float32)
            state_ego_gravity[i, off + 3 : off + 6] = c1.astype(np.float32)
            state_ego_gravity[i, off + 6 : off + 9] = c2.astype(np.float32)
            state_ego_gravity[i, off + 9 : off + 14] = hd.finger_curls_5d
            state_ego_gravity[i, off + 14] = hd.gripper_aperture_m

        spd_l = float(np.linalg.norm(lh.wrist_vel_world_mps)) if lh.detected else 0.0
        spd_r = float(np.linalg.norm(rh.wrist_vel_world_mps)) if rh.detected else 0.0
        is_manip_active[i] = bool(
            (i in active_seg_frames)
            or (max(spd_l, spd_r) >= 0.04)
            or (max(float(fr.tactile_left.contact_prob), float(fr.tactile_right.contact_prob)) >= 0.35)
        )

        if len(fr.canonical_delta_action) == 16:
            canonical_delta[i] = np.asarray(fr.canonical_delta_action, dtype=np.float32)

        tl, tr = fr.tactile_left, fr.tactile_right
        tactile[i, 0] = tl.contact_prob
        tactile[i, 1:7] = tl.contact_zones_6d
        tactile[i, 7] = tl.normal_force_proxy_01
        tactile[i, 8] = tl.slip_proxy_01
        tactile[i, 9] = tr.contact_prob
        tactile[i, 10:16] = tr.contact_zones_6d
        tactile[i, 16] = tr.normal_force_proxy_01
        tactile[i, 17] = tr.slip_proxy_01

    action = np.zeros_like(state, dtype=np.float32)
    if n >= 2:
        action[:-1] = state[1:] - state[:-1]
        action[-1] = action[-2]

    chunk_rel_se3 = compute_chunk_relative_se3_actions(ir.frames, chunk_horizon=16)

    return {
        "observation.state": state,
        "observation.state_ego_gravity": state_ego_gravity,
        "action": action,
        "action.canonical_delta": canonical_delta,
        "action.chunk_relative_se3": chunk_rel_se3,
        "observation.tactile": tactile,
        "observation.camera_pose_world": cam_pose,
        "observation.hand_valid": hand_valid,
        "observation.proprio_valid": proprio_valid,
        "observation.is_manipulation_active": is_manip_active,
        "timestamp": timestamps,
    }


def _array_stats(arr: np.ndarray) -> dict[str, Any]:
    if arr.size == 0:
        return {"min": [], "max": [], "mean": [], "std": [], "q01": [], "q99": [], "count": [0]}
    f = np.asarray(arr, dtype=np.float64)
    if f.ndim == 1:
        f = f[:, None]
    q01 = np.percentile(f, 1, axis=0)
    q99 = np.percentile(f, 99, axis=0)
    return {
        "min": [round(float(v), 6) for v in np.min(f, axis=0)],
        "max": [round(float(v), 6) for v in np.max(f, axis=0)],
        "mean": [round(float(v), 6) for v in np.mean(f, axis=0)],
        "std": [round(float(v), 6) for v in np.std(f, axis=0)],
        "q01": [round(float(v), 6) for v in q01],
        "q99": [round(float(v), 6) for v in q99],
        "count": [int(f.shape[0])],
    }


def export_lerobot_v3(
    ir: EpisodeIR,
    retargeted: dict[str, EmbodimentTrajectory],
    src_video: Path,
    out_dir: Path,
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Export LeRobotDataset v3.0 Parquet + synced sanitized MP4 + Parquet/JSONL metadata."""
    lr_root = out_dir / "lerobot_v3"
    data_dir = lr_root / "data" / "chunk-000"
    vid_dir = lr_root / "videos" / "observation.images.ego" / "chunk-000"
    meta_dir = lr_root / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    for d in (data_dir, vid_dir, meta_dir, ep_meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    arrays = _build_embodiment_agnostic_arrays(ir)
    n = len(ir.frames)

    seg_lookup = np.zeros(n, dtype=np.int64)
    subtask_lookup = np.zeros(n, dtype=np.int64)
    task_to_idx: dict[str, int] = {str(ir.language.task_goal): 0}
    tasks_list = [{"task_index": 0, "task": str(ir.language.task_goal)}]
    for seg in ir.segments:
        t_txt = str(seg.semantic_description or ir.language.task_goal)
        if t_txt not in task_to_idx:
            task_to_idx[t_txt] = len(tasks_list)
            tasks_list.append({"task_index": task_to_idx[t_txt], "task": t_txt})
        t_idx = task_to_idx[t_txt]
        s0 = max(0, seg.start_frame)
        s1 = min(n - 1, seg.end_frame)
        if s1 >= s0:
            seg_lookup[s0 : s1 + 1] = t_idx
            subtask_lookup[s0 : s1 + 1] = int(seg.subtask_id)

    subtasks_rows: list[dict[str, Any]] = []
    for st in ir.language.subtasks:
        subtasks_rows.append(
            {
                "subtask_index": int(st.get("subtask_id", len(subtasks_rows))),
                "subtask": str(st.get("goal", ir.language.task_goal)),
                "start_frame": int(st.get("start_frame", 0)),
                "end_frame": int(st.get("end_frame", max(0, n - 1))),
                "start_s": float(st.get("start_s", 0.0)),
                "end_s": float(st.get("end_s", ir.video.duration_s)),
            }
        )
    if not subtasks_rows:
        subtasks_rows.append(
            {
                "subtask_index": 0,
                "subtask": ir.language.task_goal,
                "start_frame": 0,
                "end_frame": max(0, n - 1),
                "start_s": 0.0,
                "end_s": float(ir.video.duration_s),
            }
        )

    cols: dict[str, Any] = {
        "observation.state": pa.array(
            arrays["observation.state"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "observation.state_ego_gravity": pa.array(
            arrays["observation.state_ego_gravity"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "action": pa.array(
            arrays["action"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "action.canonical_delta": pa.array(
            arrays["action.canonical_delta"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "action.chunk_relative_se3": pa.array(
            arrays["action.chunk_relative_se3"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "observation.tactile": pa.array(
            arrays["observation.tactile"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "observation.camera_pose_world": pa.array(
            arrays["observation.camera_pose_world"].tolist(),
            type=pa.list_(pa.float32()),
        ),
        "observation.hand_valid": pa.array(
            arrays["observation.hand_valid"].tolist(),
            type=pa.list_(pa.int64()),
        ),
        "observation.proprio_valid": pa.array(
            arrays["observation.proprio_valid"].tolist(),
            type=pa.bool_(),
        ),
        "observation.is_manipulation_active": pa.array(
            arrays["observation.is_manipulation_active"].tolist(),
            type=pa.bool_(),
        ),
        "timestamp": pa.array(arrays["timestamp"], type=pa.float64()),
        "frame_index": pa.array(np.arange(n, dtype=np.int64), type=pa.int64()),
        "episode_index": pa.array(np.zeros(n, dtype=np.int64), type=pa.int64()),
        "index": pa.array(np.arange(n, dtype=np.int64), type=pa.int64()),
        "task_index": pa.array(seg_lookup, type=pa.int64()),
        "subtask_index": pa.array(subtask_lookup, type=pa.int64()),
    }

    retargeted_features: dict[str, Any] = {}
    for emb_name, emb_traj in retargeted.items():
        if emb_traj.qpos.ndim == 2 and emb_traj.qpos.shape[1] > 0:
            q_key = f"retargeted.{emb_name}.qpos"
            a_key = f"retargeted.{emb_name}.action"
            cols[q_key] = pa.array(
                emb_traj.qpos.astype(np.float32).tolist(),
                type=pa.list_(pa.float32()),
            )
            cols[a_key] = pa.array(
                emb_traj.actions.astype(np.float32).tolist(),
                type=pa.list_(pa.float32()),
            )
            retargeted_features[q_key] = {
                "dtype": "float32",
                "shape": [int(emb_traj.qpos.shape[1])],
                "names": list(emb_traj.joint_names),
                "units": "rad_or_m",
            }
            retargeted_features[a_key] = {
                "dtype": "float32",
                "shape": [int(emb_traj.actions.shape[1])],
                "names": list(emb_traj.joint_names),
                "units": "rad_or_m_target",
            }
            f_key = f"retargeted.{emb_name}.feasible"
            f_arr = (
                np.asarray(emb_traj.feasible_mask, dtype=bool)
                if (emb_traj.feasible_mask is not None and len(emb_traj.feasible_mask) == n)
                else np.all(np.isfinite(emb_traj.qpos), axis=1)
            )
            cols[f_key] = pa.array(f_arr.tolist(), type=pa.bool_())
            retargeted_features[f_key] = {
                "dtype": "bool",
                "shape": [1],
                "description": "Per-frame kinematic feasibility mask (finite, within limits/velocity/table/FK tolerance).",
            }

    parquet_path = data_dir / "file-000.parquet"
    pq.write_table(pa.table(cols), parquet_path, compression="zstd")

    mp4_path = vid_dir / "file-000.mp4"
    privacy_report = export_sanitized_mp4(
        src_video=src_video,
        dst_video=mp4_path,
        cfg=cfg.privacy,
        crf=cfg.export.video_crf,
        target_fps=(ir.video.processing_fps if cfg.runtime.normalize_fps_cfr else None),
        expected_frames=n if n > 0 else None,
    )
    # Auto-discover synchronized multi-camera sidecars (stereo right, wrist cams, overhead)
    extra_video_keys: dict[str, Path] = {}
    extra_video_hw: dict[str, tuple[int, int]] = {}
    for cam_suffix in ("ego_right", "wrist_left", "wrist_right", "overhead"):
        for cand in (
            src_video.parent / f"{src_video.stem}.{cam_suffix}.mp4",
            src_video.parent / f"{src_video.stem}_{cam_suffix}.mp4",
        ):
            if cand.exists() and cand.resolve() != src_video.resolve():
                vkey = f"observation.images.{cam_suffix}"
                ex_dir = lr_root / "videos" / vkey / "chunk-000"
                ex_dir.mkdir(parents=True, exist_ok=True)
                ex_mp4 = ex_dir / "file-000.mp4"
                export_sanitized_mp4(
                    src_video=cand,
                    dst_video=ex_mp4,
                    cfg=cfg.privacy,
                    crf=cfg.export.video_crf,
                    target_fps=(ir.video.processing_fps if cfg.runtime.normalize_fps_cfr else None),
                    expected_frames=n if n > 0 else None,
                )
                extra_video_keys[vkey] = ex_mp4
                cap_ex = cv2.VideoCapture(str(ex_mp4))
                ew = int(cap_ex.get(cv2.CAP_PROP_FRAME_WIDTH) or ir.video.width)
                eh = int(cap_ex.get(cv2.CAP_PROP_FRAME_HEIGHT) or ir.video.height)
                cap_ex.release()
                extra_video_hw[vkey] = (max(2, eh - (eh % 2)), max(2, ew - (ew % 2)))
                break

    features_meta: dict[str, Any] = {
        "observation.images.ego": {
            "dtype": "video",
            "shape": [max(2, ir.video.height - (ir.video.height % 2)), max(2, ir.video.width - (ir.video.width % 2)), 3],
            "names": ["height", "width", "channel"],
            "info": {
                "video.fps": ir.video.processing_fps,
                "video.codec": "h264",
                "has_audio": False,
            },
        },
        **{
            vk: {
                "dtype": "video",
                "shape": [extra_video_hw.get(vk, (max(2, ir.video.height - (ir.video.height % 2)), max(2, ir.video.width - (ir.video.width % 2))))[0],
                          extra_video_hw.get(vk, (max(2, ir.video.height - (ir.video.height % 2)), max(2, ir.video.width - (ir.video.width % 2))))[1], 3],
                "names": ["height", "width", "channel"],
                "info": {"video.fps": ir.video.processing_fps, "video.codec": "h264", "has_audio": False},
            }
            for vk in sorted(extra_video_keys.keys())
        },
        "observation.state": {
            "dtype": "float32",
            "shape": [30],
            "names": list(STATE_30_NAMES),
            "units": "meters_rot6d_unitless",
            "coordinate_frame": "world_z_up",
        },
        "observation.state_ego_gravity": {
            "dtype": "float32",
            "shape": [30],
            "names": list(STATE_30_NAMES),
            "units": "meters_rot6d_unitless",
            "coordinate_frame": "ego_gravity_z_up_head_yaw_decoupled",
        },
        "action": {
            "dtype": "float32",
            "shape": [30],
            "names": list(ACTION_30_NAMES),
            "units": "delta_state_per_step",
            "coordinate_frame": "world_z_up",
        },
        "action.canonical_delta": {
            "dtype": "float32",
            "shape": [16],
            "names": list(CANONICAL_DELTA_ACTION_NAMES),
            "units": "m_rad_m_binary",
            "coordinate_frame": "world_z_up",
        },
        "action.chunk_relative_se3": {
            "dtype": "float32",
            "shape": [18],
            "names": list(CHUNK_RELATIVE_SE3_ACTION_NAMES),
            "units": "meters_rot6d_chunk_relative",
            "coordinate_frame": "chunk_start_wrist_se3",
            "chunk_horizon_frames": 16,
        },
        "observation.tactile": {
            "dtype": "float32",
            "shape": [18],
            "source": ir.frames[0].tactile_right.source if ir.frames else "derived_rgb_proxy",
            "is_hardware_sensor": bool(ir.frames and ir.frames[0].tactile_right.source == "hardware_sensor"),
            "warning": (
                ""
                if (ir.frames and ir.frames[0].tactile_right.source == "hardware_sensor")
                else "Derived RGB visual-kinematic proxy (normalized [0,1], NOT physical Newtons)."
            ),
        },
        "observation.camera_pose_world": {
            "dtype": "float32",
            "shape": [7],
            "units": "xyz_m_quat_xyzw",
            "coordinate_frame": "world_z_up",
        },
        "observation.hand_valid": {"dtype": "int64", "shape": [2]},
        "observation.proprio_valid": {"dtype": "bool", "shape": [1]},
        "observation.is_manipulation_active": {"dtype": "bool", "shape": [1]},
        "timestamp": {"dtype": "float64", "shape": [1], "units": "seconds"},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
        "subtask_index": {"dtype": "int64", "shape": [1]},
        **retargeted_features,
    }

    info_json = {
        "codebase_version": "v3.0",
        "robot_type": "embodiment_agnostic_human_ego",
        "coordinate_frame": "world_z_up_metric_meters",
        "depth_provenance": ir.scale_provenance.depth_provenance,
        "timestamp_cadence": (  # noqa: PLC3002
            lambda _ts, _dt: {
                "expected_dt_s": round(_dt, 6),
                "max_jitter_s": round(float(np.max(np.abs(np.diff(_ts) - _dt))), 6) if len(_ts) >= 2 else 0.0,
                "within_lerobot_tolerance": bool((float(np.max(np.abs(np.diff(_ts) - _dt))) if len(_ts) >= 2 else 0.0) <= 0.0005),
            }
        )(np.asarray([float(fr.timestamp_s) for fr in ir.frames], dtype=np.float64), 1.0 / max(float(ir.video.processing_fps), 1e-6)),
        "total_episodes": 1,
        "total_frames": n,
        "total_tasks": len(tasks_list),
        "total_subtasks": len(subtasks_rows),
        "total_chunks": 1,
        "fps": ir.video.processing_fps,
        "chunks_size": 1000,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "scale_provenance": ir.scale_provenance.model_dump(),
        "features": features_meta,
    }
    (meta_dir / "info.json").write_text(json.dumps(info_json, indent=2), encoding="utf-8")

    stats_json = {
        "observation.state": _array_stats(arrays["observation.state"]),
        "observation.state_ego_gravity": _array_stats(arrays["observation.state_ego_gravity"]),
        "action": _array_stats(arrays["action"]),
        "action.canonical_delta": _array_stats(arrays["action.canonical_delta"]),
        "action.chunk_relative_se3": _array_stats(arrays["action.chunk_relative_se3"]),
        "observation.tactile": _array_stats(arrays["observation.tactile"]),
        "observation.camera_pose_world": _array_stats(arrays["observation.camera_pose_world"]),
    }
    for emb_name, emb_traj in sorted(retargeted.items()):
        if emb_traj.qpos.ndim == 2 and emb_traj.qpos.shape[0] == n and emb_traj.qpos.shape[1] > 0:
            stats_json[f"retargeted.{emb_name}.qpos"] = _array_stats(emb_traj.qpos.astype(np.float32))
            stats_json[f"retargeted.{emb_name}.action"] = _array_stats(emb_traj.actions.astype(np.float32))
            f_arr_s = (
                np.asarray(emb_traj.feasible_mask, dtype=np.float32)
                if (emb_traj.feasible_mask is not None and len(emb_traj.feasible_mask) == n)
                else np.all(np.isfinite(emb_traj.qpos), axis=1).astype(np.float32)
            )
            stats_json[f"retargeted.{emb_name}.feasible"] = _array_stats(f_arr_s)
    (meta_dir / "stats.json").write_text(json.dumps(stats_json, indent=2), encoding="utf-8")

    (meta_dir / "tasks.jsonl").unlink(missing_ok=True)
    pq.write_table(
        pa.table(
            {
                "task_index": pa.array([r["task_index"] for r in tasks_list], type=pa.int64()),
                "task": pa.array([str(r["task"]) for r in tasks_list], type=pa.string()),
            }
        ),
        meta_dir / "tasks.parquet",
    )

    pq.write_table(
        pa.table(
            {
                "subtask_index": pa.array(
                    [r["subtask_index"] for r in subtasks_rows], type=pa.int64()
                ),
                "subtask": pa.array([r["subtask"] for r in subtasks_rows], type=pa.string()),
                "start_frame": pa.array(
                    [r["start_frame"] for r in subtasks_rows], type=pa.int64()
                ),
                "end_frame": pa.array([r["end_frame"] for r in subtasks_rows], type=pa.int64()),
                "start_s": pa.array([r["start_s"] for r in subtasks_rows], type=pa.float64()),
                "end_s": pa.array([r["end_s"] for r in subtasks_rows], type=pa.float64()),
            }
        ),
        meta_dir / "subtasks.parquet",
    )

    (meta_dir / "episodes.jsonl").unlink(missing_ok=True)
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0], type=pa.int64()),
                "episode_id": pa.array([ir.episode_id], type=pa.string()),
                "tasks": pa.array([[ir.language.task_goal]], type=pa.list_(pa.string())),
                "length": pa.array([n], type=pa.int64()),
                "data/chunk_index": pa.array([0], type=pa.int64()),
                "data/file_index": pa.array([0], type=pa.int64()),
                "dataset_from_index": pa.array([0], type=pa.int64()),
                "dataset_to_index": pa.array([n], type=pa.int64()),
                "videos/observation.images.ego/chunk_index": pa.array([0], type=pa.int64()),
                "videos/observation.images.ego/file_index": pa.array([0], type=pa.int64()),
                "videos/observation.images.ego/from_timestamp": pa.array([0.0], type=pa.float64()),
                "videos/observation.images.ego/to_timestamp": pa.array(
                    [round(float(n) / max(float(ir.video.processing_fps), 1e-6), 6)], type=pa.float64()
                ),
                **{
                    k_col: v_arr
                    for vk in sorted(extra_video_keys.keys())
                    for k_col, v_arr in (
                        (f"videos/{vk}/chunk_index", pa.array([0], type=pa.int64())),
                        (f"videos/{vk}/file_index", pa.array([0], type=pa.int64())),
                        (f"videos/{vk}/from_timestamp", pa.array([0.0], type=pa.float64())),
                        (f"videos/{vk}/to_timestamp", pa.array([round(float(n) / max(float(ir.video.processing_fps), 1e-6), 6)], type=pa.float64())),
                    )
                },
                "robot_readiness_score": pa.array(
                    [float(ir.quality.robot_readiness_score)], type=pa.float32()
                ),
                "quality_verdict": pa.array([str(ir.quality.verdict)], type=pa.string()),
                "environment_tag": pa.array([str(ir.language.environment_tag)], type=pa.string()),
                "domain_taxonomy": pa.array([str(ir.language.domain_taxonomy)], type=pa.string()),
                "depth_provenance": pa.array(
                    [str(ir.scale_provenance.depth_provenance)], type=pa.string()
                ),
            }
        ),
        ep_meta_dir / "file-000.parquet",
    )

    if cfg.export.include_groot_modality_json:
        modality_json = {
            "state": {
                "left_wrist_pos": {"start": 0, "end": 3},
                "left_wrist_rot6d": {"start": 3, "end": 9},
                "left_finger_curls": {"start": 9, "end": 14},
                "left_gripper": {"start": 14, "end": 15},
                "right_wrist_pos": {"start": 15, "end": 18},
                "right_wrist_rot6d": {"start": 18, "end": 24},
                "right_finger_curls": {"start": 24, "end": 29},
                "right_gripper": {"start": 29, "end": 30},
            },
            "action": {
                "left_wrist_delta": {"start": 0, "end": 15, "absolute": False},
                "right_wrist_delta": {"start": 15, "end": 30, "absolute": False},
                "canonical_bimanual_se3_delta": {
                    "original_key": "action.canonical_delta",
                    "start": 0,
                    "end": 16,
                    "absolute": False,
                },
                "chunk_relative_se3": {
                    "original_key": "action.chunk_relative_se3",
                    "start": 0,
                    "end": 18,
                    "absolute": False,
                },
                **{
                    f"retargeted_{emb_name}": {
                        "original_key": f"retargeted.{emb_name}.action",
                        "start": 0,
                        "end": int(emb_traj.actions.shape[1]),
                        "absolute": False,
                    }
                    for emb_name, emb_traj in sorted(retargeted.items())
                    if emb_traj.actions.ndim == 2 and emb_traj.actions.shape[1] > 0
                },
            },
            "tactile": {
                "left_hand_9d": {
                    "start": 0,
                    "end": 9,
                    "source": ir.frames[0].tactile_left.source if ir.frames else "derived_rgb_proxy",
                },
                "right_hand_9d": {
                    "start": 9,
                    "end": 18,
                    "source": ir.frames[0].tactile_right.source if ir.frames else "derived_rgb_proxy",
                },
            },
            "video": {
                "ego_view": {"original_key": "observation.images.ego"},
                **{vk.split(".")[-1]: {"original_key": vk} for vk in sorted(extra_video_keys.keys())},
            },
            "annotation": {
                "human.action.task_description": {"original_key": "task_index"},
                "human.action.subtask_description": {"original_key": "subtask_index"},
            },
        }
        (meta_dir / "modality.json").write_text(json.dumps(modality_json, indent=2), encoding="utf-8")

    from src.egoannotate.groot_bridge import write_relative_stats_json
    from src.egoannotate.v2a_groot_harness import build_multichannel_annotations
    write_relative_stats_json(lr_root, horizon=16)
    mc_path = meta_dir / "multichannel_annotations.json"
    mc_path.write_text(json.dumps(build_multichannel_annotations(ir), indent=2), encoding="utf-8")

    return {
        "multichannel_annotations_json": str(mc_path),
        "root": str(lr_root),
        "parquet": str(parquet_path),
        "video": str(mp4_path),
        "tasks_parquet": str(meta_dir / "tasks.parquet"),
        "subtasks_parquet": str(meta_dir / "subtasks.parquet"),
        "episodes_parquet": str(ep_meta_dir / "file-000.parquet"),
        "frames": n,
        "privacy": privacy_report,
    }


def export_rlds_oxe(
    ir: EpisodeIR,
    out_dir: Path,
) -> dict[str, Any]:
    """Export Open X-Embodiment / RLDS-compatible episode tensors and schema descriptors."""
    rlds_dir = out_dir / "rlds"
    rlds_dir.mkdir(parents=True, exist_ok=True)
    arrays = _build_embodiment_agnostic_arrays(ir)
    n = len(ir.frames)

    is_first = np.zeros(n, dtype=bool)
    is_last = np.zeros(n, dtype=bool)
    is_terminal = np.zeros(n, dtype=bool)
    if n > 0:
        is_first[0] = True
        is_last[-1] = True
        is_terminal[-1] = True

    step_instructions = [ir.language.task_goal] * n
    for seg in ir.segments:
        if seg.semantic_description:
            for fi in range(max(0, seg.start_frame), min(n, seg.end_frame + 1)):
                step_instructions[fi] = seg.semantic_description

    npz_path = rlds_dir / "episode_000000.npz"
    np.savez_compressed(
        npz_path,
        observation_state=arrays["observation.state"],
        observation_tactile=arrays["observation.tactile"],
        observation_camera_pose=arrays["observation.camera_pose_world"],
        observation_hand_valid=arrays["observation.hand_valid"],
        observation_proprio_valid=arrays["observation.proprio_valid"],
        action=arrays["action"],
        action_canonical_delta=arrays["action.canonical_delta"],
        timestamp=arrays["timestamp"],
        is_first=is_first,
        is_last=is_last,
        is_terminal=is_terminal,
    )

    manifest = {
        "format": "rlds_oxe_compatible",
        "episode_id": ir.episode_id,
        "num_steps": n,
        "fps": ir.video.processing_fps,
        "task_goal": ir.language.task_goal,
        "environment_tag": ir.language.environment_tag,
        "domain_taxonomy": ir.language.domain_taxonomy,
        "tactile_source": ir.frames[0].tactile_right.source if ir.frames else "derived_rgb_proxy",
        "scale_provenance": ir.scale_provenance.model_dump(),
        "files": {"episode_npz": npz_path.name, "instructions_json": "step_instructions.json"},
    }
    (rlds_dir / "dataset_info.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (rlds_dir / "step_instructions.json").write_text(json.dumps(step_instructions), encoding="utf-8")
    return {"root": str(rlds_dir), "npz": str(npz_path), "steps": n}


def _read_compact_video_array(video_path: Path, n_frames: int, target_h: int = 16) -> np.ndarray | None:
    if not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    ok0, first_bgr = cap.read()
    if not ok0 or first_bgr is None:
        cap.release()
        return None
    h, w = int(first_bgr.shape[0]), int(first_bgr.shape[1])
    aspect = float(w) / max(float(h), 1.0)
    min_dim = max(16, int(target_h))
    dims = [
        (cand, max(min_dim, round(cand * aspect)))
        if aspect >= 1.0
        else (max(min_dim, round(cand / max(aspect, 1e-6))), cand)
        for cand in range(min_dim, 97)
    ]

    def _aspect_delta(pair: tuple[int, int]) -> float:
        return abs((float(pair[1]) / float(pair[0])) - aspect) / max(aspect, 1e-6)

    th, tw = next(
        (pair for pair in dims if _aspect_delta(pair) < 0.015),
        min(dims, key=_aspect_delta),
    )
    arr = np.zeros((max(n_frames, 1), th, tw, 3), dtype=np.uint8)
    idx = 0
    last_rgb: np.ndarray | None = None
    try:
        while idx < n_frames:
            if idx == 0:
                ok, bgr = True, first_bgr
            else:
                ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            arr[idx] = rgb
            last_rgb = rgb
            idx += 1
        while idx < n_frames and last_rgb is not None:
            arr[idx] = last_rgb
            idx += 1
    finally:
        cap.release()
    return arr[:n_frames] if idx > 0 else None


def export_canonical_hdf5(
    ir: EpisodeIR,
    retargeted: dict[str, EmbodimentTrajectory],
    out_dir: Path,
    sanitized_mp4: Path | None = None,
) -> dict[str, Any]:
    """Export gzip-compressed canonical HDF5 containing IR world streams + all retargeted embodiments."""
    h5_path = out_dir / "episode_canonical.h5"
    arrays = _build_embodiment_agnostic_arrays(ir)

    with h5py.File(h5_path, "w") as hf:
        hf.attrs["schema_version"] = ir.schema_version
        hf.attrs["episode_id"] = ir.episode_id
        hf.attrs["total_frames"] = len(ir.frames)
        hf.attrs["is_full_video_processed"] = bool(ir.video.is_full_video_processed)
        hf.attrs["fps"] = float(ir.video.processing_fps)
        hf.attrs["scale_source"] = ir.scale_provenance.scale_source
        hf.attrs["depth_provenance"] = ir.scale_provenance.depth_provenance
        hf.attrs["scale_uncertainty_pct"] = float(ir.scale_provenance.scale_uncertainty_pct)
        hf.attrs["is_calibrated_metric"] = bool(ir.scale_provenance.is_calibrated_metric)
        hf.attrs["tactile_source"] = (
            ir.frames[0].tactile_right.source if ir.frames else "derived_rgb_proxy"
        )
        hf.attrs["robot_readiness_score"] = float(ir.quality.robot_readiness_score)
        hf.attrs["task_goal"] = ir.language.task_goal

        if sanitized_mp4 is not None and len(ir.frames) > 0:
            compact_rgb = _read_compact_video_array(sanitized_mp4, len(ir.frames), target_h=16)
            if compact_rgb is not None:
                g_obs = hf.create_group("obs")
                chunk_t = min(300, max(1, len(compact_rgb)))
                g_obs.create_dataset(
                    "image",
                    data=compact_rgb,
                    chunks=(chunk_t, compact_rgb.shape[1], compact_rgb.shape[2], 3),
                    compression="gzip",
                    compression_opts=6,
                    shuffle=True,
                )

        g_world = hf.create_group("world")
        for key, arr in arrays.items():
            clean_key = key.replace(".", "_")
            arr_out = arr.astype(np.float32) if (key != "timestamp" and arr.dtype == np.float64) else arr
            g_world.create_dataset(clean_key, data=arr_out, compression="gzip", compression_opts=6, shuffle=True)

        g_ret = hf.create_group("retargeted")
        for emb_name, traj in retargeted.items():
            ge = g_ret.create_group(emb_name)
            ge.attrs["embodiment_class"] = traj.embodiment_class
            ge.attrs["joint_names_json"] = json.dumps(traj.joint_names)
            ge.attrs["metrics_json"] = json.dumps(traj.metrics)
            ge.create_dataset("qpos", data=np.asarray(traj.qpos, dtype=np.float32), compression="gzip", compression_opts=6, shuffle=True)
            ge.create_dataset("actions", data=np.asarray(traj.actions, dtype=np.float32), compression="gzip", compression_opts=6, shuffle=True)
            if traj.feasible_mask is not None:
                ge.create_dataset("feasible", data=np.asarray(traj.feasible_mask, dtype=bool), compression="gzip", compression_opts=6)
            ge.create_dataset(
                "fk_pos_error_mm",
                data=np.asarray(traj.fk_pos_error_mm, dtype=np.float32),
                compression="gzip",
                compression_opts=6,
                shuffle=True,
            )

    return {
        "hdf5": str(h5_path),
        "size_bytes": h5_path.stat().st_size,
        "embodiments": sorted(retargeted.keys()),
    }


def export_parquet_and_json_sidecar(
    ir: EpisodeIR,
    out_dir: Path,
) -> dict[str, Any]:
    """Export canonical frame-level Parquet table + full Pydantic-validated JSON IR sidecar."""
    pq_dir = out_dir / "parquet_json"
    pq_dir.mkdir(parents=True, exist_ok=True)
    arrays = _build_embodiment_agnostic_arrays(ir)
    table = pa.table(
        {
            "frame_idx": pa.array([f.frame_idx for f in ir.frames], type=pa.int64()),
            "timestamp_s": pa.array(arrays["timestamp"], type=pa.float64()),
            "state_30d": pa.array(
                arrays["observation.state"].tolist(), type=pa.list_(pa.float32())
            ),
            "action_30d": pa.array(arrays["action"].tolist(), type=pa.list_(pa.float32())),
            "canonical_delta_16d": pa.array(
                arrays["action.canonical_delta"].tolist(), type=pa.list_(pa.float32())
            ),
            "tactile_18d": pa.array(
                arrays["observation.tactile"].tolist(), type=pa.list_(pa.float32())
            ),
            "camera_pose_7d": pa.array(
                arrays["observation.camera_pose_world"].tolist(),
                type=pa.list_(pa.float32()),
            ),
            "hand_valid_2d": pa.array(
                arrays["observation.hand_valid"].tolist(), type=pa.list_(pa.int64())
            ),
            "proprio_valid": pa.array(
                arrays["observation.proprio_valid"].tolist(), type=pa.bool_()
            ),
        }
    )
    pq_path = pq_dir / "frames.parquet"
    pq.write_table(table, pq_path)

    ir_json_path = pq_dir / "episode_ir.json"
    ir_json_path.write_text(ir.model_dump_json(), encoding="utf-8")
    return {"parquet": str(pq_path), "ir_json": str(ir_json_path)}


def _mcap_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def _mcap_record(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def export_mcap_ros2(ir: EpisodeIR, out_dir: Path, retargeted: dict[str, EmbodimentTrajectory] | None = None) -> dict[str, Any]:
    """Export standard MCAP v0 binary container with ROS 2 & Foxglove Studio 3D visualization channels."""
    mcap_path = out_dir / f"{ir.episode_id}.mcap"
    buf = bytearray(); buf.extend(_MCAP_MAGIC)
    buf.extend(_mcap_record(0x01, _mcap_str("ros2") + _mcap_str("egoannotate-v4-foxglove")))
    schemas = [
        (1, "egoannotate.FrameTelemetry", {"type": "object", "properties": {"frame_idx": {"type": "integer"}, "camera_pose_world": {"type": "array"}}}),
        (2, "foxglove.FrameTransforms", {"type": "object", "properties": {"transforms": {"type": "array"}}}),
        (3, "foxglove.SceneUpdate", {"type": "object", "properties": {"entities": {"type": "array"}}}),
        (4, "sensor_msgs.JointState", {"type": "object", "properties": {"embodiment": {"type": "string"}, "name": {"type": "array"}, "position": {"type": "array"}}}),
    ]
    for sid, sname, sdict in schemas:
        sb = json.dumps(sdict).encode("utf-8")
        buf.extend(_mcap_record(0x03, struct.pack("<H", sid) + _mcap_str(sname) + _mcap_str("jsonschema") + struct.pack("<I", len(sb)) + sb))
    channels = [(1, 1, "/ego/telemetry"), (2, 2, "/tf"), (3, 3, "/hands/scene_update")]
    primary_emb = None
    if retargeted:
        for cand in ("franka_panda", "unitree_g1_upper", *sorted(retargeted.keys())):
            if cand in retargeted and retargeted[cand].qpos.ndim == 2 and retargeted[cand].qpos.shape[0] == len(ir.frames):
                primary_emb = (cand, retargeted[cand]); channels.append((4, 4, "/robot/joint_states")); break
    for cid, sid, topic in channels:
        buf.extend(_mcap_record(0x04, struct.pack("<HH", cid, sid) + _mcap_str(topic) + _mcap_str("json") + struct.pack("<I", 0)))
    total_records = 0
    for seq, fr in enumerate(ir.frames):
        ts_ns = round(float(fr.timestamp_s) * 1e9)
        stamp = {"sec": int(ts_ns // 1_000_000_000), "nsec": int(ts_ns % 1_000_000_000)}
        p1 = json.dumps({"frame_idx": fr.frame_idx, "camera_pose_world": fr.camera_pose.pos_world_m + fr.camera_pose.quat_xyzw_world,
                         "left_wrist_world_m": fr.left_hand.wrist_pos_world_m, "right_wrist_world_m": fr.right_hand.wrist_pos_world_m,
                         "canonical_delta_action": fr.canonical_delta_action, "contact_event_tags": fr.contact_event_tags, "proprio_valid": fr.proprio_valid,
                         "objects": [{"track_id": int(o.track_id), "label": str(o.label), "role": str(o.role), "pos_world_m": list(o.pos_world_m)} for o in fr.objects[:4]]}).encode("utf-8")
        buf.extend(_mcap_record(0x05, struct.pack("<HIQQ", 1, seq, ts_ns, ts_ns) + p1)); total_records += 1
        cp, cq = fr.camera_pose.pos_world_m, fr.camera_pose.quat_xyzw_world
        tfs = [{"timestamp": stamp, "parent_frame_id": "world", "child_frame_id": "ego_camera",
                "translation": {"x": cp[0], "y": cp[1], "z": cp[2]}, "rotation": {"x": cq[0], "y": cq[1], "z": cq[2], "w": cq[3]}}]
        spheres = []
        for s_lbl, ho, rgba in (("left_hand", fr.left_hand, {"r": 0.1, "g": 0.8, "b": 1.0, "a": 0.9}), ("right_hand", fr.right_hand, {"r": 1.0, "g": 0.4, "b": 0.2, "a": 0.9})):
            if ho.detected:
                hp, hq = ho.wrist_pos_world_m, ho.wrist_quat_xyzw_world
                tfs.append({"timestamp": stamp, "parent_frame_id": "world", "child_frame_id": s_lbl,
                            "translation": {"x": hp[0], "y": hp[1], "z": hp[2]}, "rotation": {"x": hq[0], "y": hq[1], "z": hq[2], "w": hq[3]}})
                spheres.append({"pose": {"position": {"x": hp[0], "y": hp[1], "z": hp[2]}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}}, "size": {"x": 0.035, "y": 0.035, "z": 0.035}, "color": rgba})
        buf.extend(_mcap_record(0x05, struct.pack("<HIQQ", 2, seq, ts_ns, ts_ns) + json.dumps({"transforms": tfs}).encode("utf-8"))); total_records += 1
        obj_cubes = [
            {"pose": {"position": {"x": o.pos_world_m[0], "y": o.pos_world_m[1], "z": o.pos_world_m[2]}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}},
             "size": {"x": 0.05, "y": 0.05, "z": 0.05}, "color": {"r": 1.0, "g": 0.85, "b": 0.15, "a": 0.85}}
            for o in fr.objects[:4] if len(o.pos_world_m) == 3 and any(abs(float(v)) > 1e-4 for v in o.pos_world_m)
        ]
        buf.extend(_mcap_record(0x05, struct.pack("<HIQQ", 3, seq, ts_ns, ts_ns) + json.dumps({"entities": [{"timestamp": stamp, "frame_id": "world", "id": "ego_hands", "spheres": spheres, "cubes": obj_cubes}]}).encode("utf-8"))); total_records += 1
        if primary_emb is not None:
            en, et = primary_emb
            js = json.dumps({"timestamp": stamp, "embodiment": en, "name": list(et.joint_names), "position": [round(float(v), 5) for v in et.qpos[seq]]}).encode("utf-8")
            buf.extend(_mcap_record(0x05, struct.pack("<HIQQ", 4, seq, ts_ns, ts_ns) + js)); total_records += 1
    buf.extend(_mcap_record(0x0F, struct.pack("<I", 0)))
    buf.extend(_mcap_record(0x02, struct.pack("<QQI", 0, 0, 0)))
    buf.extend(_MCAP_MAGIC)
    mcap_path.write_bytes(bytes(buf))
    return {"mcap": str(mcap_path), "messages": len(ir.frames), "total_mcap_records": total_records, "topics": [t for _, _, t in channels], "size_bytes": mcap_path.stat().st_size}

def export_dataset_card(ir: EpisodeIR, out_dir: Path) -> dict[str, Any]:
    """Generate commercial dataset_card.json + Apache-2.0/MIT license audit manifest."""
    for mod_name in (
        "src.egoannotate.geometry_world",
        "src.egoannotate.perception_hands",
        "src.egoannotate.perception_hands_rtmw",
        "src.egoannotate.perception_objects",
        "src.egoannotate.semantics",
        "src.egoannotate.gpu_backends_v4",
    ):
        importlib.import_module(mod_name)

    card = {
        "schema_version": ir.schema_version,
        "episode_id": ir.episode_id,
        "created_utc": ir.created_utc,
        "task_goal": ir.language.task_goal,
        "environment_tag": ir.language.environment_tag,
        "domain_taxonomy": ir.language.domain_taxonomy,
        "operator_ehs_metadata": ir.language.operator_ehs_metadata,
        "discovered_objects": ir.language.discovered_objects,
        "video": {
            "width": ir.video.width,
            "height": ir.video.height,
            "source_fps": ir.video.source_fps,
            "processing_fps": ir.video.processing_fps,
            "processed_frames": ir.video.processed_frames,
            "duration_s": ir.video.duration_s,
            "is_full_video_processed": ir.video.is_full_video_processed,
        },
        "depth_provenance": ir.scale_provenance.depth_provenance,
        "backends_executed": ir.provenance.get("backends_executed", {}),
        "degradations": ir.provenance.get("degradations", []),
        "coordinate_frames": _build_3frame_ego_summary(ir),
        "scale_provenance": ir.scale_provenance.model_dump(),
        "quality": {
            "robot_readiness_score": ir.quality.robot_readiness_score,
            "verdict": ir.quality.verdict,
            "flags": ir.quality.flags,
        },
        "privacy_audit": ir.privacy_audit,
        "retargeting_summary": ir.retargeting_summary,
        "commercial_license_manifest": REGISTRY.audit_table(),
    }
    card_path = out_dir / "dataset_card.json"
    card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return {"dataset_card": str(card_path)}


def export_all_formats(
    ir: EpisodeIR,
    retargeted: dict[str, EmbodimentTrajectory],
    src_video: Path,
    out_dir: Path,
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Run all configured exporters from the single embodiment-agnostic IR."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    if "lerobot_v3" in cfg.export.formats:
        lr = export_lerobot_v3(ir, retargeted, src_video, out_dir, cfg)
        summary["lerobot_v3"] = lr
        ir.privacy_audit = lr["privacy"]
    if "rlds" in cfg.export.formats:
        summary["rlds"] = export_rlds_oxe(ir, out_dir)
    if "hdf5" in cfg.export.formats:
        san_mp4 = Path(summary["lerobot_v3"]["video"]) if "lerobot_v3" in summary else None
        summary["hdf5"] = export_canonical_hdf5(ir, retargeted, out_dir, sanitized_mp4=san_mp4)
    if "parquet_json" in cfg.export.formats:
        summary["parquet_json"] = export_parquet_and_json_sidecar(ir, out_dir)
    if "mcap" in cfg.export.formats:
        summary["mcap"] = export_mcap_ros2(ir, out_dir, retargeted=retargeted)
    if cfg.export.generate_dataset_card:
        summary["dataset_card"] = export_dataset_card(ir, out_dir)
    return summary


def _build_3frame_ego_summary(ir: EpisodeIR) -> dict[str, Any]:
    """Summarize live 3-frame (camera, head-yaw-decoupled ego_gravity, world) hand coordinates."""
    from src.egoannotate.geometry_world import compute_ego_gravity_frame_pose
    ego_pts: list[list[float]] = []
    for fr in ir.frames:
        hd = fr.right_hand if fr.right_hand.detected else (fr.left_hand if fr.left_hand.detected else None)
        if hd is not None:
            ego_pts.append(compute_ego_gravity_frame_pose(fr.camera_pose, hd)["ego_gravity_frame_m"])
    return {
        "frames_exported": ["camera_frame", "ego_gravity_frame", "world_frame"],
        "ego_gravity_valid_frames": len(ego_pts),
        "ego_gravity_mean_m": [round(float(x), 4) for x in np.mean(ego_pts, axis=0)] if ego_pts else [0.0, 0.0, 0.0],
        "table_plane_z_world_m": ir.scale_provenance.table_plane_z_world_m,
    }
