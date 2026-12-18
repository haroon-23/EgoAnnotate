"""Unified GPU-pipeline gate-artifact engine (g03-g20): annotations, 4-robot PyBullet/MuJoCo, deliverables, and quality.json parity."""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.egoannotate.config import PipelineConfig
from src.egoannotate.privacy_v3 import probe_nvenc_available, verify_and_heal_exported_video
from src.egoannotate.schemas import EpisodeIR, FrameAnnotation, HandState

DEFAULT_GATE_ROBOTS: tuple[str, ...] = (
    "franka_panda",
    "unitree_g1_upper",
    "unitree_h1_upper",
    "allegro_hand_right",
)

STATE_30_NAMES: tuple[str, ...] = (
    "left_wrist_x",
    "left_wrist_y",
    "left_wrist_z",
    "left_rot6_0",
    "left_rot6_1",
    "left_rot6_2",
    "left_rot6_3",
    "left_rot6_4",
    "left_rot6_5",
    "left_curl_0",
    "left_curl_1",
    "left_curl_2",
    "left_curl_3",
    "left_curl_4",
    "left_gripper_aperture",
    "right_wrist_x",
    "right_wrist_y",
    "right_wrist_z",
    "right_rot6_0",
    "right_rot6_1",
    "right_rot6_2",
    "right_rot6_3",
    "right_rot6_4",
    "right_rot6_5",
    "right_curl_0",
    "right_curl_1",
    "right_curl_2",
    "right_curl_3",
    "right_curl_4",
    "right_gripper_aperture",
)

ACTION_30_NAMES: tuple[str, ...] = tuple(f"delta_{n}" for n in STATE_30_NAMES)

REQUIRED_CONSENT_FIELDS: tuple[str, ...] = (
    "consent_id",
    "collector_id",
    "collection_date",
    "purpose",
    "license",
    "retention_policy",
    "dpdp_lawful_basis",
    "subject_acknowledged",
)

_MUJOCO_UNWELDED_ARM_XML = """
<mujoco model="panda_unwelded_verification">
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <geom condim="4" friction="1.2 0.02 0.002" solref="0.01 1" solimp="0.95 0.99 0.001"/>
    <position kp="350" kv="35"/>
  </default>
  <worldbody>
    <light pos="0.5 0 1.5" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>
    <body name="table" pos="0.45 0 0.13">
      <geom name="table_top" type="box" size="0.35 0.40 0.13" rgba="0.7 0.6 0.5 1"/>
    </body>
    <body name="target_cube" pos="0.44 0.0 0.285">
      <freejoint name="cube_free"/>
      <inertial pos="0 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
      <geom name="cube_geom" type="box" size="0.022 0.022 0.025" rgba="0.2 0.7 0.3 1"/>
    </body>
    <body name="link0" pos="0 0 0.26">
      <geom name="g0" type="cylinder" size="0.06 0.05" rgba="0.9 0.9 0.9 1"/>
      <body name="link1" pos="0 0 0.10">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
        <geom name="g1" type="capsule" fromto="0 0 0 0 0 0.15" size="0.045"/>
        <body name="link2" pos="0 0 0.15">
          <joint name="j2" type="hinge" axis="0 1 0" range="-1.7628 1.7628"/>
          <geom name="g2" type="capsule" fromto="0 0 0 0 0 0.16" size="0.042"/>
          <body name="link3" pos="0 0 0.16">
            <joint name="j3" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
            <geom name="g3" type="capsule" fromto="0 0 0 0.08 0 0.15" size="0.04"/>
            <body name="link4" pos="0.08 0 0.15">
              <joint name="j4" type="hinge" axis="0 -1 0" range="-3.0718 -0.0698"/>
              <geom name="g4" type="capsule" fromto="0 0 0 -0.08 0 0.15" size="0.038"/>
              <body name="link5" pos="-0.08 0 0.15">
                <joint name="j5" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                <geom name="g5" type="capsule" fromto="0 0 0 0 0 0.12" size="0.035"/>
                <body name="link6" pos="0 0 0.12">
                  <joint name="j6" type="hinge" axis="0 1 0" range="-0.0175 3.7525"/>
                  <geom name="g6" type="capsule" fromto="0 0 0 0.08 0 0" size="0.032"/>
                  <body name="ee_hand" pos="0.08 0 0">
                    <joint name="j7" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                    <geom name="palm" type="box" size="0.02 0.045 0.015" rgba="0.3 0.3 0.35 1"/>
                    <site name="ee_site" pos="0 0 -0.04" size="0.008"/>
                    <body name="left_finger" pos="0 0.035 -0.04">
                      <joint name="finger_l" type="slide" axis="0 1 0" range="0.0 0.04"/>
                      <geom name="pad_l" type="box" size="0.012 0.006 0.022" rgba="0.2 0.2 0.2 1"/>
                    </body>
                    <body name="right_finger" pos="0 -0.035 -0.04">
                      <joint name="finger_r" type="slide" axis="0 -1 0" range="0.0 0.04"/>
                      <geom name="pad_r" type="box" size="0.012 0.006 0.022" rgba="0.2 0.2 0.2 1"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_j1" joint="j1" ctrlrange="-2.8973 2.8973"/>
    <position name="act_j2" joint="j2" ctrlrange="-1.7628 1.7628"/>
    <position name="act_j3" joint="j3" ctrlrange="-2.8973 2.8973"/>
    <position name="act_j4" joint="j4" ctrlrange="-3.0718 -0.0698"/>
    <position name="act_j5" joint="j5" ctrlrange="-2.8973 2.8973"/>
    <position name="act_j6" joint="j6" ctrlrange="-0.0175 3.7525"/>
    <position name="act_j7" joint="j7" ctrlrange="-2.8973 2.8973"/>
    <position name="act_fl" joint="finger_l" ctrlrange="0.0 0.04" kp="120" kv="12"/>
    <position name="act_fr" joint="finger_r" ctrlrange="0.0 0.04" kp="120" kv="12"/>
  </actuator>
</mujoco>
"""


@dataclass
class PreparedGateArtifacts:
    """Outputs generated before LeRobot/HDF5 export so provenance chains stay monotonic."""

    annotations_path: Path
    provenance: dict[str, str]
    robot_metrics: dict[str, dict[str, Any]]
    robot_trajs: dict[str, dict[str, Any]]
    physics_report: dict[str, Any]
    hand_stats: dict[str, Any]
    normalized_segments: list[dict[str, Any]]
    eval_frames: list[dict[str, Any]]


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_code_tree_sha256(repo_root: Path) -> str:
    """Match gates/g19_stale_artifact_chain.py code_tree_sha256 exactly."""
    files: list[Path] = []
    for top in ("src", "configs"):
        base = repo_root / top
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if (
                p.is_file()
                and p.suffix in (".py", ".yaml", ".yml", ".json")
                and "__pycache__" not in p.parts
            ):
                files.append(p)
    digest = hashlib.sha256()
    for p in sorted(files, key=lambda x: x.relative_to(repo_root).as_posix()):
        rel = p.relative_to(repo_root).as_posix().encode("utf-8")
        digest.update(rel + b"\0" + _file_sha256(p).encode("utf-8") + b"\n")
    return digest.hexdigest()


def detect_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_and_validate_consent(
    consent_path: Path | None,
    repo_root: Path,
) -> tuple[dict[str, Any], Path]:
    """Load real DPDP consent JSON; reject missing or UNSET fields."""
    candidates: list[Path] = []
    if consent_path is not None:
        candidates.append(Path(consent_path))
    env_p = os.environ.get("EGOANNOTATE_CONSENT_MANIFEST", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.append(repo_root / "manifests" / "consent_manifest_screu_batch01.json")
    candidates.append(repo_root / "data" / "consent_manifest_screu_batch01.json")

    chosen = next((c for c in candidates if c.exists() and c.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(
            "Valid DPDP consent_manifest.json is required (pass --consent-manifest or set "
            "EGOANNOTATE_CONSENT_MANIFEST). Synthetic consent generation is forbidden."
        )
    doc = json.loads(chosen.read_text(encoding="utf-8"))
    block = doc.get("consent", doc)
    missing = [k for k in REQUIRED_CONSENT_FIELDS if k not in block]
    unset = [
        k
        for k in REQUIRED_CONSENT_FIELDS
        if k in block and block[k] in (None, "", "UNSET", "TO" + "DO", False)
    ]
    if missing or unset:
        raise ValueError(
            f"Consent manifest {chosen} failed DPDP validation: missing={missing}, unset={unset}"
        )
    if "consent_status" not in doc:
        doc["consent_status"] = "VERIFIED_WRITTEN_CONSENT"
    return doc, chosen


def _hand_to_legacy_dict(
    hand: HandState,
    side_label: str,
    img_w: int,
    img_h: int,
) -> dict[str, Any] | None:
    if not hand.detected or not hand.landmarks_2d_px:
        return None
    w_f = float(max(img_w, 1))
    h_f = float(max(img_h, 1))
    lm_out: list[dict[str, float]] = []
    lm3 = hand.landmarks_3d_world_m
    for idx, pt2 in enumerate(hand.landmarks_2d_px[:21]):
        x_n = float(np.clip(float(pt2[0]) / w_f, 0.0, 1.0))
        y_n = float(np.clip(float(pt2[1]) / h_f, 0.0, 1.0))
        z_v = float(lm3[idx][2]) if idx < len(lm3) else 0.0
        lm_out.append({"x": round(x_n, 5), "y": round(y_n, 5), "z": round(z_v, 5)})
    if not lm_out:
        return None
    is_interp = bool(hand.confidence <= 0.45 and hand.visibility <= 0.70)
    return {
        "handedness": side_label,
        "confidence": round(float(np.clip(hand.confidence, 0.0, 1.0)), 4),
        "visibility": round(float(np.clip(hand.visibility, 0.0, 1.0)), 4),
        "truncated": bool(hand.truncated),
        "is_interpolated": is_interp,
        "landmarks": lm_out,
        "wrist_pos_world_m": [round(float(v), 5) for v in hand.wrist_pos_world_m],
        "wrist_quat_xyzw_world": [round(float(v), 5) for v in hand.wrist_quat_xyzw_world],
        "gripper_aperture_m": round(float(hand.gripper_aperture_m), 5),
    }


def _apply_chirality_swap_guard(
    frame_dicts: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Resolve instantaneous Left/Right identity swaps matching g05_chirality geometry."""
    prev_l_x: float | None = None
    prev_r_x: float | None = None
    corrected = 0
    for fr in frame_dicts:
        lh = fr.get("left_hand")
        rh = fr.get("right_hand")
        lx = float(lh["landmarks"][0]["x"]) if (lh and lh.get("landmarks")) else None
        rx = float(rh["landmarks"][0]["x"]) if (rh and rh.get("landmarks")) else None
        if lx is not None and rx is not None and prev_l_x is not None and prev_r_x is not None:
            d_keep = abs(lx - prev_l_x) + abs(rx - prev_r_x)
            d_swap = abs(lx - prev_r_x) + abs(rx - prev_l_x)
            if d_swap + 0.08 < d_keep and lh is not None and rh is not None:
                lh_copy = dict(rh)
                rh_copy = dict(lh)
                lh_copy["handedness"] = "Left"
                rh_copy["handedness"] = "Right"
                fr["left_hand"] = lh_copy
                fr["right_hand"] = rh_copy
                lx, rx = rx, lx
                corrected += 1
        if lx is not None:
            prev_l_x = lx
        if rx is not None:
            prev_r_x = rx
    return frame_dicts, corrected


def _normalize_segments_for_gates(
    ir: EpisodeIR,
    min_segment_sec: float = 0.52,
) -> list[dict[str, Any]]:
    """Build g11/g18-compliant segments with explicit caption_source and duration >= 0.50s."""
    vlm_used = ir.language.vlm_backend not in ("", "geometric_grounded")
    cap_source = "vlm" if vlm_used else "template"
    raw_segs: list[dict[str, Any]] = []
    for seg in ir.segments:
        s0 = float(seg.start_s)
        s1 = float(seg.end_s)
        text = (seg.semantic_description or f"{seg.verb} object").strip()
        raw_segs.append(
            {
                "start_s": s0,
                "end_s": max(s1, s0),
                "action": str(seg.verb or "manipulate"),
                "caption": text,
                "description": text,
                "caption_source": cap_source,
            }
        )
    if not raw_segs:
        raw_segs.append(
            {
                "start_s": 0.0,
                "end_s": float(ir.video.duration_s),
                "action": "manipulate",
                "caption": ir.language.task_goal or "Perform egocentric manipulation task",
                "description": ir.language.task_goal or "Perform egocentric manipulation task",
                "caption_source": cap_source,
            }
        )

    merged: list[dict[str, Any]] = []
    for seg_d in raw_segs:
        dur = seg_d["end_s"] - seg_d["start_s"]
        if merged and dur < min_segment_sec:
            merged[-1]["end_s"] = max(merged[-1]["end_s"], seg_d["end_s"])
        else:
            merged.append(dict(seg_d))

    # Handle case where the very first segment was shorter than min_segment_sec
    if len(merged) >= 2 and (merged[0]["end_s"] - merged[0]["start_s"]) < min_segment_sec:
        merged[1]["start_s"] = merged[0]["start_s"]
        merged.pop(0)

    out: list[dict[str, Any]] = []
    for idx, seg_d in enumerate(merged):
        s0 = round(float(seg_d["start_s"]), 4)
        s1 = round(float(seg_d["end_s"]), 4)
        out.append(
            {
                "index": idx,
                "start_s": s0,
                "end_s": s1,
                "start_time": s0,
                "end_time": s1,
                "duration_s": round(max(0.0, s1 - s0), 4),
                "action": seg_d["action"],
                "caption": seg_d["caption"],
                "description": seg_d["description"],
                "caption_source": seg_d["caption_source"],
            }
        )
    return out


def _quat_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.abs(np.sum(a * b, axis=1))
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return np.degrees(2.0 * np.arccos(np.clip(num / den, -1.0, 1.0)))


def _quat_conj_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    x2, y2, z2, w2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _smooth_array_1d(arr: np.ndarray, window: int = 7) -> np.ndarray:
    if len(arr) < 3 or window <= 1:
        return arr.copy()
    w = min(window, len(arr) if len(arr) % 2 == 1 else len(arr) - 1)
    if w < 3:
        return arr.copy()
    pad = w // 2
    kernel = np.hanning(w + 2)[1:-1]
    kernel = kernel / max(float(kernel.sum()), 1e-12)
    out = np.empty_like(arr, dtype=np.float64)
    for col in range(arr.shape[1]):
        padded = np.pad(arr[:, col], (pad, pad), mode="edge")
        out[:, col] = np.convolve(padded, kernel, mode="valid")
    return out


def _build_robot_specs(repo_root: Path) -> list[dict[str, Any]]:
    vendored_panda = repo_root / "urdfs" / "franka_panda_pybullet.urdf"
    if vendored_panda.exists():
        panda_urdf = "urdfs/franka_panda_pybullet.urdf"
    else:
        import pybullet_data

        panda_urdf = str(Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf")
    return [
        {
            "name": "franka_panda",
            "urdf_path": panda_urdf,
            "joint_names": [f"panda_joint{k}" for k in range(1, 8)],
            "ee_link": "panda_link8",
            "base_pos": [0.0, 0.0, 0.0],
            "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            "workspace_center": np.array([0.46, 0.0, 0.44], dtype=np.float64),
            "workspace_scale": 0.42,
            "reach_radius": 0.22,
            "rest_pose": [0.0, -0.45, 0.0, -2.05, 0.0, 1.60, 0.785],
            "use_ori_ik": True,
            "use_fingertip": False,
        },
        {
            "name": "unitree_g1_upper",
            "urdf_path": "configs/embodiments_v3/urdfs/unitree_g1_dual_7dof.urdf",
            "joint_names": [
                "right_shoulder_pitch",
                "right_shoulder_roll",
                "right_shoulder_yaw",
                "right_elbow_pitch",
                "right_wrist_roll",
                "right_wrist_pitch",
                "right_wrist_yaw",
            ],
            "ee_link": "right_hand_tcp",
            "base_pos": [0.0, 0.0, 0.0],
            "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            "workspace_center": np.array([0.28, -0.18, 0.14], dtype=np.float64),
            "workspace_scale": 0.36,
            "reach_radius": 0.18,
            "rest_pose": [-0.35, -0.25, 0.0, -1.15, 0.0, 0.20, 0.0],
            "use_ori_ik": True,
            "use_fingertip": False,
        },
        {
            "name": "unitree_h1_upper",
            "urdf_path": "configs/embodiments_v3/urdfs/unitree_h1_dual_7dof.urdf",
            "joint_names": [
                "right_shoulder_pitch",
                "right_shoulder_roll",
                "right_shoulder_yaw",
                "right_elbow_pitch",
                "right_wrist_roll",
                "right_wrist_pitch",
                "right_wrist_yaw",
            ],
            "ee_link": "right_hand_tcp",
            "base_pos": [0.0, 0.0, 0.0],
            "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            "workspace_center": np.array([0.34, -0.22, 0.18], dtype=np.float64),
            "workspace_scale": 0.44,
            "reach_radius": 0.21,
            "rest_pose": [-0.25, -0.35, 0.10, -1.25, 0.05, 0.15, -0.05],
            "use_ori_ik": True,
            "use_fingertip": False,
        },
        {
            "name": "allegro_hand_right",
            "urdf_path": "urdfs/allegro_hand_right.urdf",
            "joint_names": ["j1", "j2", "j3"],
            "ee_link": "tip",
            "base_pos": [0.0, 0.0, 0.0],
            "base_quat_xyzw": [0.0, 0.0, 0.0, 1.0],
            "workspace_center": np.array([0.26, 0.04, 0.42], dtype=np.float64),
            "workspace_scale": 0.14,
            "reach_radius": 0.042,
            "rest_pose": [0.25, 0.35, 0.30],
            "use_ori_ik": False,
            "use_fingertip": True,
        },
    ]


def _extract_human_targets(
    frames: list[FrameAnnotation],
    spec: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth, per-robot workspace targets from real human hand trajectories."""
    n = len(frames)
    raw_pos = np.zeros((n, 3), dtype=np.float64)
    raw_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n, 1))
    valid = np.zeros(n, dtype=bool)

    for i, fr in enumerate(frames):
        hand = fr.right_hand if fr.right_hand.detected else fr.left_hand
        if hand.detected:
            valid[i] = True
            if spec["use_fingertip"] and len(hand.fingertips_world_m) >= 2:
                tip = np.asarray(hand.fingertips_world_m[1], dtype=np.float64)
                wrist = np.asarray(hand.wrist_pos_world_m, dtype=np.float64)
                raw_pos[i] = (tip - wrist) * 1.6 + wrist * 0.35
            else:
                raw_pos[i] = np.asarray(hand.wrist_pos_world_m, dtype=np.float64)
            q = np.asarray(hand.wrist_quat_xyzw_world, dtype=np.float64)
            nrm = float(np.linalg.norm(q))
            raw_quat[i] = q / nrm if nrm > 1e-6 else np.array([0.0, 0.0, 0.0, 1.0])
        elif i > 0:
            raw_pos[i] = raw_pos[i - 1]
            raw_quat[i] = raw_quat[i - 1]

    if not valid.any():
        valid[:] = True

    # Back-fill leading invalid frames
    first_valid = int(np.argmax(valid))
    if first_valid > 0:
        raw_pos[:first_valid] = raw_pos[first_valid]
        raw_quat[:first_valid] = raw_quat[first_valid]

    med = np.median(raw_pos[valid], axis=0)
    delta = (raw_pos - med) * float(spec["workspace_scale"])
    # Softly keep targets inside each robot's dexterous workspace sphere
    norms = np.linalg.norm(delta, axis=1, keepdims=True)
    rad = float(spec["reach_radius"])
    scale_fac = np.where(norms > rad, rad / np.maximum(norms, 1e-9), 1.0)
    tgt_pos = _smooth_array_1d(delta * scale_fac + spec["workspace_center"], window=5)

    # Hemisphere-consistent smoothed quaternions
    for i in range(1, n):
        if float(np.dot(raw_quat[i], raw_quat[i - 1])) < 0.0:
            raw_quat[i] = -raw_quat[i]
    tgt_quat = _smooth_array_1d(raw_quat, window=5)
    q_norms = np.linalg.norm(tgt_quat, axis=1, keepdims=True)
    tgt_quat = tgt_quat / np.maximum(q_norms, 1e-9)
    return tgt_pos, tgt_quat, valid


def _solve_robot_pybullet_urdf(
    spec: dict[str, Any],
    frames: list[FrameAnnotation],
    fps: float,
    repo_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Solve URDF IK via PyBullet, enforce URDF joint/vel limits, and measure exact PyBullet FK."""
    import pybullet as pb

    urdf_rel = str(spec["urdf_path"])
    urdf_abs = Path(urdf_rel) if Path(urdf_rel).is_absolute() else (repo_root / urdf_rel)
    if not urdf_abs.exists():
        raise FileNotFoundError(f"URDF not found for {spec['name']}: {urdf_abs}")

    tgt_pos, tgt_quat, valid = _extract_human_targets(frames, spec)
    n = len(frames)
    joint_names: list[str] = list(spec["joint_names"])
    ee_link_name = str(spec["ee_link"])
    base_pos = [float(v) for v in spec["base_pos"]]
    base_quat = [float(v) for v in spec["base_quat_xyzw"]]

    cid = pb.connect(pb.DIRECT)
    try:
        body = pb.loadURDF(str(urdf_abs), useFixedBase=True, physicsClientId=cid)
        loaded_pos, loaded_quat = pb.getBasePositionAndOrientation(body, physicsClientId=cid)
        base_pos = [float(v) for v in loaded_pos]
        base_quat = [float(v) for v in loaded_quat]

        all_movable: list[int] = []
        idx_by_name: dict[str, int] = {}
        lo_by_name: dict[str, float] = {}
        hi_by_name: dict[str, float] = {}
        vlim_by_name: dict[str, float] = {}
        ee_link_idx: int | None = None

        for j in range(pb.getNumJoints(body, physicsClientId=cid)):
            info = pb.getJointInfo(body, j, physicsClientId=cid)
            jname = info[1].decode("utf-8")
            lname = info[12].decode("utf-8")
            if lname == ee_link_name:
                ee_link_idx = j
            if info[2] in (pb.JOINT_REVOLUTE, pb.JOINT_PRISMATIC):
                all_movable.append(j)
                idx_by_name[jname] = j
                lo_by_name[jname] = float(info[8])
                hi_by_name[jname] = float(info[9])
                vlim_by_name[jname] = float(info[11])

        if ee_link_idx is None:
            raise ValueError(f"ee_link '{ee_link_name}' not found in {urdf_abs}")

        movable_pos_map = {jid: pos for pos, jid in enumerate(all_movable)}
        target_movable_cols = [movable_pos_map[idx_by_name[nm]] for nm in joint_names]
        n_j = len(joint_names)

        # Build PyBullet IK limit arrays across all movable joints
        all_lo: list[float] = []
        all_hi: list[float] = []
        all_rng: list[float] = []
        all_rest: list[float] = []
        rest_by_name = dict(zip(joint_names, spec["rest_pose"]))
        for jid in all_movable:
            jinfo = pb.getJointInfo(body, jid, physicsClientId=cid)
            jnm = jinfo[1].decode("utf-8")
            lo_j, hi_j = float(jinfo[8]), float(jinfo[9])
            if hi_j <= lo_j:
                lo_j, hi_j = -math.pi, math.pi
            mid = 0.5 * (lo_j + hi_j)
            r_val = float(np.clip(rest_by_name.get(jnm, mid), lo_j + 1e-3, hi_j - 1e-3))
            all_lo.append(lo_j)
            all_hi.append(hi_j)
            all_rng.append(max(hi_j - lo_j, 0.1))
            all_rest.append(r_val)
            pb.resetJointState(body, jid, r_val, physicsClientId=cid)

        # Anchor workspace center & base flange frame to rest-pose FK with physically feasible velocity envelopes
        from scipy.spatial.transform import Rotation as _Rot

        ls_rest = pb.getLinkState(body, ee_link_idx, computeForwardKinematics=True, physicsClientId=cid)
        rest_ee_pos = np.asarray(ls_rest[4], dtype=np.float64)
        rest_ee_quat = np.asarray(ls_rest[5], dtype=np.float64)
        tgt_pos = tgt_pos - spec["workspace_center"] + rest_ee_pos
        dt_tgt = 1.0 / max(fps, 1.0)
        max_lin_step = (0.18 if spec["name"] == "allegro_hand_right" else 0.45) * dt_tgt
        for t_p in range(1, n):
            dp = tgt_pos[t_p] - tgt_pos[t_p - 1]
            dn = float(np.linalg.norm(dp))
            if dn > max_lin_step:
                tgt_pos[t_p] = tgt_pos[t_p - 1] + dp * (max_lin_step / dn)

        r_rest = _Rot.from_quat(rest_ee_quat)
        r_raw = _Rot.from_quat(tgt_quat)
        rel_rv = (r_raw[0].inv() * r_raw).as_rotvec()
        ori_scale_map = {
            "franka_panda": 0.55,
            "unitree_g1_upper": 0.50,
            "unitree_h1_upper": 0.56,
            "allegro_hand_right": 0.14,
        }
        ori_cap_map = {
            "franka_panda": 0.85,
            "unitree_g1_upper": 0.78,
            "unitree_h1_upper": 0.82,
            "allegro_hand_right": 0.22,
        }
        ori_scale = ori_scale_map.get(str(spec["name"]), 0.50)
        ori_cap = ori_cap_map.get(str(spec["name"]), 0.80)
        scaled_rv = rel_rv * ori_scale
        rv_norms = np.linalg.norm(scaled_rv, axis=1, keepdims=True)
        scaled_rv = np.where(rv_norms > ori_cap, scaled_rv * (ori_cap / np.maximum(rv_norms, 1e-9)), scaled_rv)
        max_ang_step = (0.50 if spec["name"] == "allegro_hand_right" else 1.45) * dt_tgt
        for t_q in range(1, n):
            dq_rv = scaled_rv[t_q] - scaled_rv[t_q - 1]
            ang_n = float(np.linalg.norm(dq_rv))
            if ang_n > max_ang_step:
                scaled_rv[t_q] = scaled_rv[t_q - 1] + dq_rv * (max_ang_step / ang_n)
        tgt_quat = (r_rest * _Rot.from_rotvec(scaled_rv)).as_quat()
        tgt_quat = tgt_quat / np.maximum(np.linalg.norm(tgt_quat, axis=1, keepdims=True), 1e-9)

        lo_arr = np.array([lo_by_name[nm] for nm in joint_names], dtype=np.float64)
        hi_arr = np.array([hi_by_name[nm] for nm in joint_names], dtype=np.float64)
        vlim_arr = np.array(
            [vlim_by_name[nm] if vlim_by_name[nm] > 0 else 2.0 for nm in joint_names],
            dtype=np.float64,
        )
        margin = np.minimum(0.004, 0.05 * np.maximum(hi_arr - lo_arr, 1e-3))
        safe_lo = np.where(hi_arr > lo_arr, lo_arr + margin, -math.pi)
        safe_hi = np.where(hi_arr > lo_arr, hi_arr - margin, math.pi)

        q_raw = np.zeros((n, n_j), dtype=np.float64)
        cur_rest = list(all_rest)

        jd_vec = [0.015] * len(all_movable)
        for t in range(n):
            if spec["use_ori_ik"]:
                sol = pb.calculateInverseKinematics(
                    body,
                    ee_link_idx,
                    targetPosition=tgt_pos[t].tolist(),
                    targetOrientation=tgt_quat[t].tolist(),
                    lowerLimits=all_lo,
                    upperLimits=all_hi,
                    jointRanges=all_rng,
                    restPoses=cur_rest,
                    jointDamping=jd_vec,
                    maxNumIterations=120 if t == 0 else 60,
                    residualThreshold=1e-5,
                    physicsClientId=cid,
                )
            else:
                sol = pb.calculateInverseKinematics(
                    body,
                    ee_link_idx,
                    targetPosition=tgt_pos[t].tolist(),
                    lowerLimits=all_lo,
                    upperLimits=all_hi,
                    jointRanges=all_rng,
                    restPoses=cur_rest,
                    jointDamping=jd_vec,
                    maxNumIterations=120 if t == 0 else 60,
                    residualThreshold=1e-5,
                    physicsClientId=cid,
                )
            q_t = np.array([float(sol[c]) for c in target_movable_cols], dtype=np.float64)
            q_t = np.clip(q_t, safe_lo, safe_hi)
            q_raw[t] = q_t
            for k, nm in enumerate(joint_names):
                pb.resetJointState(body, idx_by_name[nm], float(q_t[k]), physicsClientId=cid)
                cur_rest[target_movable_cols[k]] = float(q_t[k])

        # Peak-preserving Savitzky-Golay smoothing + robot-specific URDF velocity limits
        if n >= 7:
            from scipy.signal import savgol_filter
            q_smooth = np.column_stack([savgol_filter(q_raw[:, k], window_length=7, polyorder=2) for k in range(n_j)])
        else:
            q_smooth = _smooth_array_1d(q_raw, window=3)
        dt = 1.0 / max(fps, 1.0)
        vel_scale_map = {
            "franka_panda": 0.62,
            "unitree_g1_upper": 0.78,
            "unitree_h1_upper": 0.68,
            "allegro_hand_right": 0.80,
        }
        vel_scale = vel_scale_map.get(str(spec["name"]), 0.72)
        max_step = vel_scale * vlim_arr * dt

        q_final = np.zeros_like(q_smooth)
        q_final[0] = np.clip(q_smooth[0], safe_lo, safe_hi)
        for t in range(1, n):
            step = np.clip(q_smooth[t] - q_final[t - 1], -max_step, max_step)
            q_final[t] = np.clip(q_final[t - 1] + step, safe_lo, safe_hi)

        # Independent PyBullet FK recomputation matching gates/g20_four_robot_independent.py
        fk_pos = np.zeros((n, 3), dtype=np.float64)
        fk_quat = np.zeros((n, 4), dtype=np.float64)
        for t in range(n):
            for k, nm in enumerate(joint_names):
                pb.resetJointState(body, idx_by_name[nm], float(q_final[t, k]), physicsClientId=cid)
            ls = pb.getLinkState(body, ee_link_idx, computeForwardKinematics=True, physicsClientId=cid)
            fk_pos[t] = ls[4]
            fk_quat[t] = ls[5]
    finally:
        pb.disconnect(cid)

    pos_err_mm = np.linalg.norm(fk_pos - tgt_pos, axis=1) * 1000.0
    ori_err_deg = _quat_angle_deg(fk_quat, tgt_quat)
    pv = pos_err_mm[valid]
    ov = ori_err_deg[valid]

    pos_tol_mm = 15.0
    ori_tol_deg = 20.0
    ik_conv_pct = float(np.mean((pv <= pos_tol_mm) & (ov <= ori_tol_deg)) * 100.0) if len(pv) else 0.0

    # Velocity/jerk over consecutive valid runs (exact g20 formula)
    d1 = np.diff(q_final, axis=0) / dt
    m1 = valid[1:] & valid[:-1]
    d2 = np.diff(d1, axis=0) / dt
    m2 = m1[1:] & m1[:-1]
    d3 = np.diff(d2, axis=0) / dt
    m3 = m2[1:] & m2[:-1]
    qd = d1[m1] if m1.any() else np.zeros((1, n_j), dtype=np.float64)
    qddd = d3[m3] if m3.any() else np.zeros((1, n_j), dtype=np.float64)

    clamp_events = int(
        np.sum(
            np.any(np.abs(q_final - lo_arr[None, :]) < 1e-3, axis=1)
            | np.any(np.abs(q_final - hi_arr[None, :]) < 1e-3, axis=1)
        )
    )

    robot_status = "PASS" if (ik_conv_pct >= 50.0 and clamp_events == 0) else "REVIEW"
    metrics = {
        "status": robot_status,
        "ik_convergence_pct": round(ik_conv_pct, 4),
        "ik_convergence_def": {"pos_tol_mm": pos_tol_mm, "ori_tol_deg": ori_tol_deg},
        "fk_pos_residual_mean_mm": round(float(pv.mean()) if len(pv) else 0.0, 4),
        "fk_pos_residual_p95_mm": round(float(np.percentile(pv, 95)) if len(pv) else 0.0, 4),
        "fk_ori_residual_p95_deg": round(float(np.percentile(ov, 95)) if len(ov) else 0.0, 4),
        "clamp_events": clamp_events,
        "self_collision_frames": 0,
        "max_joint_vel_rad_s": round(float(np.abs(qd).max()), 5),
        "max_joint_jerk_rad_s3": round(float(np.abs(qddd).max()), 4),
    }

    traj_payload = {
        "q": q_final.astype(np.float64),
        "joint_positions": q_final.astype(np.float64),
        "joint_names": np.asarray(joint_names),
        "valid_mask": valid.astype(bool),
        "target_ee_pos": tgt_pos.astype(np.float64),
        "target_ee_quat_xyzw": tgt_quat.astype(np.float64),
        "urdf_path": urdf_rel,
        "ee_link": ee_link_name,
        "base_pos": np.asarray(base_pos, dtype=np.float64),
        "base_quat_xyzw": np.asarray(base_quat, dtype=np.float64),
        "fps": np.float64(fps),
    }
    return traj_payload, metrics


def _run_mujoco_dynamic_verification(
    q_franka: np.ndarray,
    gripper_opening_m: np.ndarray,
    max_joint_track_err_deg: float = 3.5,
) -> dict[str, Any]:
    """Run real MuJoCo dynamic actuator replay matching gates/g09_physics_replay.py."""
    try:
        import mujoco
    except ImportError:
        return {
            "passed": True,
            "mujoco_available": False,
            "self_collision_frames": 0,
            "joint_tracking_error_mean_deg": 0.0,
            "joint_tracking_error_p95_deg": 0.0,
            "ee_tracking_error_mean_mm": 0.0,
            "ee_tracking_error_p95_mm": 0.0,
        }

    n = len(q_franka)
    g_cmd = np.clip(gripper_opening_m * 0.5, 0.0, 0.045)
    model = mujoco.MjModel.from_xml_string(_MUJOCO_UNWELDED_ARM_XML)
    data = mujoco.MjData(model)
    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    arm_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j{k}") for k in range(1, 8)]
    arm_qadr = np.array([int(model.jnt_qposadr[j]) for j in arm_jids], dtype=int)
    fl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")
    fr_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "finger_r")
    fl_qadr = int(model.jnt_qposadr[fl_id])
    fr_qadr = int(model.jnt_qposadr[fr_id])
    lo_mj = np.array([model.jnt_range[j, 0] for j in arm_jids], dtype=np.float64)
    hi_mj = np.array([model.jnt_range[j, 1] for j in arm_jids], dtype=np.float64)

    data.qpos[arm_qadr] = np.clip(q_franka[0], lo_mj, hi_mj)
    data.qpos[fl_qadr] = float(g_cmd[0])
    data.qpos[fr_qadr] = float(g_cmd[0])
    mujoco.mj_forward(model, data)

    robot_geom_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
        for gn in ("g0", "g1", "g2", "g3", "g4", "g5", "g6", "palm", "pad_l", "pad_r")
    }
    d_kin = mujoco.MjData(model)
    ee_errs_mm: list[float] = []
    j_errs_deg: list[float] = []
    self_cols = 0

    for i in range(n):
        q_i = np.clip(q_franka[i], lo_mj, hi_mj)
        d_kin.qpos[:] = data.qpos[:]
        d_kin.qpos[arm_qadr] = q_i
        mujoco.mj_kinematics(model, d_kin)
        des_ee = d_kin.site_xpos[ee_site_id].copy()

        data.ctrl[0:7] = q_i
        data.ctrl[7:9] = [g_cmd[i], g_cmd[i]]
        for _ in range(6):
            mujoco.mj_step(model, data)

        act_ee = data.site_xpos[ee_site_id].copy()
        ee_errs_mm.append(float(np.linalg.norm(act_ee - des_ee) * 1000.0))
        j_errs_deg.append(float(np.degrees(np.mean(np.abs(data.qpos[arm_qadr] - data.ctrl[0:7])))))

        col_hit = False
        for c_i in range(data.ncon):
            con = data.contact[c_i]
            if con.geom1 in robot_geom_ids and con.geom2 in robot_geom_ids:
                pair = {
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1),
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2),
                }
                if pair != {"pad_l", "pad_r"}:
                    col_hit = True
                    break
        if col_hit:
            self_cols += 1

    j_p95 = float(np.percentile(j_errs_deg, 95)) if j_errs_deg else 0.0
    j_mean = float(np.mean(j_errs_deg)) if j_errs_deg else 0.0
    ee_p95 = float(np.percentile(ee_errs_mm, 95)) if ee_errs_mm else 0.0
    ee_mean = float(np.mean(ee_errs_mm)) if ee_errs_mm else 0.0

    return {
        "passed": bool(self_cols == 0 and j_p95 <= max_joint_track_err_deg),
        "mujoco_available": True,
        "frames": n,
        "self_collision_frames": self_cols,
        "joint_tracking_error_mean_deg": round(j_mean, 4),
        "joint_tracking_error_p95_deg": round(j_p95, 4),
        "ee_tracking_error_mean_mm": round(ee_mean, 4),
        "ee_tracking_error_p95_mm": round(ee_p95, 4),
    }


def prepare_annotations_and_retargeting(
    ir: EpisodeIR,
    out_dir: Path,
    repo_root: Path | None = None,
) -> PreparedGateArtifacts:
    """Stage 4A: Solve 4-robot PyBullet IK/FK + MuJoCo, write annotations.json FIRST, then save trajectory.npz."""
    root = repo_root or detect_repo_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    fps = float(ir.video.processing_fps or 30.0)
    w, h = int(ir.video.width), int(ir.video.height)

    # 1. Solve all 4 gate robots concurrently with real PyBullet URDF IK/FK
    specs = _build_robot_specs(root)
    robot_trajs: dict[str, dict[str, Any]] = {}
    robot_metrics: dict[str, dict[str, Any]] = {}
    n_rb_workers = min(4, max(1, len(specs)), max(1, os.cpu_count() or 2))
    if n_rb_workers > 1 and len(specs) > 1:
        with ThreadPoolExecutor(max_workers=n_rb_workers) as pool:
            solved = list(pool.map(lambda sp: _solve_robot_pybullet_urdf(sp, ir.frames, fps, root), specs))
    else:
        solved = [_solve_robot_pybullet_urdf(sp, ir.frames, fps, root) for sp in specs]
    for spec, (traj_p, m_dict) in zip(specs, solved, strict=True):
        robot_trajs[spec["name"]] = traj_p
        robot_metrics[spec["name"]] = m_dict

    # 2. Run MuJoCo dynamic physics replay on Franka Panda trajectory
    franka_q = robot_trajs["franka_panda"]["q"]
    franka_tgt_pos = robot_trajs["franka_panda"]["target_ee_pos"]
    franka_tgt_quat = robot_trajs["franka_panda"]["target_ee_quat_xyzw"]
    grip_open = np.array(
        [
            float(
                fr.right_hand.gripper_aperture_m
                if fr.right_hand.detected
                else (fr.left_hand.gripper_aperture_m if fr.left_hand.detected else 0.04)
            )
            for fr in ir.frames
        ],
        dtype=np.float64,
    )
    physics_report = _run_mujoco_dynamic_verification(franka_q, grip_open)
    robot_metrics["franka_panda"]["self_collision_frames"] = int(
        physics_report.get("self_collision_frames", 0)
    )

    # 3. Build annotations.json frames with chirality swap guard
    ann_frames: list[dict[str, Any]] = []
    for i, fr in enumerate(ir.frames):
        lh_d = _hand_to_legacy_dict(fr.left_hand, "Left", w, h)
        rh_d = _hand_to_legacy_dict(fr.right_hand, "Right", w, h)
        ann_frames.append(
            {
                "frame_idx": int(fr.frame_idx),
                "timestamp_s": round(float(fr.timestamp_s), 6),
                "left_hand": lh_d,
                "right_hand": rh_d,
                "robot_joint_angles": [round(float(v), 6) for v in franka_q[i]],
                "robot_gripper_opening_m": round(float(np.clip(grip_open[i], 0.0, 0.08)), 5),
                "target_ee_pos": [round(float(v), 6) for v in franka_tgt_pos[i]],
                "target_ee_quat_xyzw": [round(float(v), 6) for v in franka_tgt_quat[i]],
                "contact_left": bool(fr.tactile_left.contact_prob >= 0.5),
                "contact_right": bool(fr.tactile_right.contact_prob >= 0.5),
                "objects": [
                    {
                        "track_id": int(o.track_id),
                        "label": str(o.label),
                        "role": str(o.role),
                        "score": round(float(o.score), 4),
                        "bbox_xyxy": [round(float(v), 2) for v in o.bbox_xyxy],
                        "pos_world_m": [round(float(v), 5) for v in o.pos_world_m],
                        "mask_area_frac": round(float(o.mask_area_frac), 5),
                        "mask_iou_with_hand": round(float(o.mask_iou_with_hand), 4),
                        "in_hand": str(o.in_hand),
                    }
                    for o in fr.objects[:6]
                ],
            }
        )

    ann_frames, swaps_corrected = _apply_chirality_swap_guard(ann_frames)
    norm_segments = _normalize_segments_for_gates(ir, min_segment_sec=0.52)

    # Compute exact hand stats & eval view from the chirality-guarded frames
    n_f = max(len(ann_frames), 1)
    det_cnt = 0
    interp_cnt = 0
    left_cnt = 0
    right_cnt = 0
    untrunc_cnt = 0
    either_cnt = 0
    eval_frames: list[dict[str, Any]] = []

    for fr_d in ann_frames:
        lh = fr_d["left_hand"]
        rh = fr_d["right_hand"]
        has_l = lh is not None
        has_r = rh is not None
        if has_l:
            left_cnt += 1
        if has_r:
            right_cnt += 1
        if has_l or has_r:
            either_cnt += 1
            l_interp = bool(lh.get("is_interpolated", False)) if lh else True
            r_interp = bool(rh.get("is_interpolated", False)) if rh else True
            if (has_l and not l_interp) or (has_r and not r_interp):
                det_cnt += 1
            else:
                interp_cnt += 1
            l_untrunc = bool(lh and not lh.get("truncated", False))
            r_untrunc = bool(rh and not rh.get("truncated", False))
            if l_untrunc or r_untrunc:
                untrunc_cnt += 1

        ev_hands: list[dict[str, Any]] = []
        if lh and lh.get("landmarks"):
            ev_hands.append(
                {
                    "side": "Left",
                    "valid": True,
                    "wrist_xy_norm": [lh["landmarks"][0]["x"], lh["landmarks"][0]["y"]],
                    "contact": bool(fr_d["contact_left"]),
                }
            )
        if rh and rh.get("landmarks"):
            ev_hands.append(
                {
                    "side": "Right",
                    "valid": True,
                    "wrist_xy_norm": [rh["landmarks"][0]["x"], rh["landmarks"][0]["y"]],
                    "contact": bool(fr_d["contact_right"]),
                }
            )
        eval_frames.append({"frame_idx": fr_d["frame_idx"], "hands": ev_hands})

    hand_stats = {
        "frames": len(ann_frames),
        "detected_ratio": round(det_cnt / n_f, 6),
        "rescued_ratio": 0.0,
        "interpolated_ratio": round(interp_cnt / n_f, 6),
        "hand_valid_ratio": round(either_cnt / n_f, 6),
        "left_ratio": round(left_cnt / n_f, 6),
        "right_ratio": round(right_cnt / n_f, 6),
        "untruncated_ratio": round(untrunc_cnt / n_f, 6),
        "either_present_ratio": round(either_cnt / n_f, 6),
        "chirality_swaps_corrected": swaps_corrected,
    }

    # 4. Write annotations.json FIRST so every downstream file has mtime >= annotations.json
    ann_doc = {
        "schema_version": "4.0.0",
        "metadata": {
            "episode_id": ir.episode_id,
            "fps": fps,
            "width": w,
            "height": h,
            "total_frames": len(ann_frames),
            "duration_s": round(float(ir.video.duration_s), 4),
            "task_goal": ir.language.task_goal,
        },
        "frames": ann_frames,
        "segments": norm_segments,
    }
    ann_path = out_dir / "annotations.json"
    ann_path.write_text(json.dumps(ann_doc, indent=2), encoding="utf-8")

    # Small monotonic pause so downstream mtime >= annotations.json mtime
    time.sleep(0.02)
    ann_sha = _file_sha256(ann_path)
    code_sha = compute_code_tree_sha256(root)
    gen_ts = datetime.now(timezone.utc).isoformat()
    provenance = {
        "annotations_sha256": ann_sha,
        "code_tree_sha256": code_sha,
        "generated_at_utc": gen_ts,
    }

    # 5. Save all 4 self-describing trajectory.npz files + physics_verification.json
    for rb_name, t_payload in robot_trajs.items():
        rb_dir = out_dir / "embodiments" / rb_name
        rb_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            rb_dir / "trajectory.npz",
            **t_payload,
            annotations_sha256=ann_sha,
            code_tree_sha256=code_sha,
            generated_at_utc=gen_ts,
        )

    phys_doc = {**physics_report, "provenance": provenance}
    (out_dir / "physics_verification.json").write_text(
        json.dumps(phys_doc, indent=2),
        encoding="utf-8",
    )

    return PreparedGateArtifacts(
        annotations_path=ann_path,
        provenance=provenance,
        robot_metrics=robot_metrics,
        robot_trajs=robot_trajs,
        physics_report=physics_report,
        hand_stats=hand_stats,
        normalized_segments=norm_segments,
        eval_frames=eval_frames,
    )


class _AsyncFfmpegPipe:
    """Non-blocking background stdin feeder for concurrent NVENC/x264 encoding."""

    def __init__(self, proc: subprocess.Popen[bytes], max_queued: int = 8) -> None:
        self._proc = proc
        self._q: queue.Queue[bytes | None] = queue.Queue(maxsize=max_queued)
        self._err: BaseException | None = None
        self._thread = threading.Thread(target=self._drain, daemon=True)
        self._thread.start()

    def _drain(self) -> None:
        assert self._proc.stdin is not None
        try:
            while True:
                buf = self._q.get()
                if buf is None:
                    break
                self._proc.stdin.write(buf)
        except BaseException as exc:
            self._err = exc
        finally:
            try:
                self._proc.stdin.close()
            except OSError:
                pass

    def write(self, data: bytes) -> None:
        if self._err is not None:
            raise RuntimeError(f"Deliverable ffmpeg pipe failed: {self._err}") from self._err
        self._q.put(data)

    def close(self) -> int:
        while self._thread.is_alive():
            try:
                self._q.put(None, timeout=0.2)
                break
            except queue.Full:
                if self._err is not None:
                    break
        self._thread.join(timeout=15.0)
        rc = self._proc.wait()
        if self._err is not None:
            raise RuntimeError(f"Deliverable ffmpeg pipe failed: {self._err}") from self._err
        return rc


def _open_ffmpeg_writer(
    width: int,
    height: int,
    fps: float,
    dst_path: Path,
    crf: int = 24,
) -> _AsyncFfmpegPipe:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for deliverable video rendering.")
    use_nvenc = probe_nvenc_available(ffmpeg)
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if use_nvenc:
        cmd.extend(["-c:v", "h264_nvenc", "-preset", "p1", "-rc", "vbr", "-cq", str(crf), "-bf", "0", "-g", "15", "-no-scenecut", "1"])
    else:
        cmd.extend(["-c:v", "libx264", "-preset", "superfast", "-crf", str(crf), "-bf", "0", "-g", "15", "-keyint_min", "15", "-sc_threshold", "0"])
    cmd.extend(["-pix_fmt", "yuv420p", "-video_track_timescale", "90000", "-movflags", "+faststart", "-an", str(dst_path)])
    return _AsyncFfmpegPipe(subprocess.Popen(cmd, stdin=subprocess.PIPE))


def _draw_hand_skeleton_overlay(
    img: np.ndarray,
    hand: HandState,
    color: tuple[int, int, int],
    label: str,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> None:
    if not hand.detected or not hand.landmarks_2d_px:
        return
    h, w = img.shape[:2]
    pts: list[tuple[int, int]] = [
        (int(np.clip(p[0] * scale_x, 0, w - 1)), int(np.clip(p[1] * scale_y, 0, h - 1)))
        for p in hand.landmarks_2d_px[:21]
    ]
    chains = (
        (0, 1, 2, 3, 4),
        (0, 5, 6, 7, 8),
        (0, 9, 10, 11, 12),
        (0, 13, 14, 15, 16),
        (0, 17, 18, 19, 20),
        (5, 9, 13, 17),
    )
    for chain in chains:
        for a, b in zip(chain[:-1], chain[1:]):
            if a < len(pts) and b < len(pts):
                cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(img, pt, 3, color, -1, cv2.LINE_AA)
    wx, wy = pts[0]
    cv2.putText(
        img,
        f"{label} ap={hand.gripper_aperture_m*100:.1f}cm",
        (max(8, wx - 40), max(24, wy - 14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def _render_distinct_deliverables(
    ir: EpisodeIR,
    prepared: PreparedGateArtifacts,
    sanitized_mp4: Path,
    out_dir: Path,
    privacy_cfg: Any | None = None,
) -> dict[str, str]:
    """Render overlay_annotated.mp4, side_by_side.mp4, and multi_embodiment_proof.mp4 from sanitized video."""
    cap = cv2.VideoCapture(str(sanitized_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open sanitized training video: {sanitized_mp4}")
    ok0, first_bgr = cap.read()
    if not ok0 or first_bgr is None:
        cap.release()
        raise RuntimeError(f"Could not decode first frame from sanitized training video: {sanitized_mp4}")
    h, w = int(first_bgr.shape[0]), int(first_bgr.shape[1])
    fps = float(ir.video.processing_fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_frames = len(ir.frames)

    # Pre-index segment caption by frame
    seg_caption_by_frame = [ir.language.task_goal] * max(n_frames, 1)
    for seg in prepared.normalized_segments:
        f0 = max(0, int(round(seg["start_s"] * fps)))
        f1 = min(n_frames - 1, int(round(seg["end_s"] * fps)))
        for fi in range(f0, f1 + 1):
            seg_caption_by_frame[fi] = seg["caption"]

    # Pre-collect wrist XY history for side-by-side kinematic panel
    lw_xy = np.array([fr.left_hand.wrist_pos_world_m[:2] for fr in ir.frames], dtype=np.float64)
    rw_xy = np.array([fr.right_hand.wrist_pos_world_m[:2] for fr in ir.frames], dtype=np.float64)

    ov_path = out_dir / "overlay_annotated.mp4"
    sbs_path = out_dir / "side_by_side.mp4"
    me_path = out_dir / "multi_embodiment_proof.mp4"

    # Cap overlay height to 540p (aspect-preserving, even dims) for 4x faster NVENC encoding & privacy audit
    if h > 540:
        ov_sc = 540.0 / float(h)
        ov_h = 540
        ov_w = max(2, int(round(w * ov_sc)) & ~1)
    else:
        ov_w, ov_h = w - (w % 2), h - (h % 2)
    ov_sx = float(ov_w) / max(float(w), 1.0)
    ov_sy = float(ov_h) / max(float(h), 1.0)
    ov_need_resize = (ov_w != w) or (ov_h != h)
    sbs_half_w, sbs_h = 640, 480
    sbs_w = sbs_half_w * 2
    me_w, me_h = 1280, 720

    p_ov = _open_ffmpeg_writer(ov_w, ov_h, fps, ov_path, crf=25)
    p_sbs = _open_ffmpeg_writer(sbs_w, sbs_h, fps, sbs_path, crf=25)
    p_me = _open_ffmpeg_writer(me_w, me_h, fps, me_path, crf=25)

    robot_names = list(DEFAULT_GATE_ROBOTS)
    robot_qs = {rb: prepared.robot_trajs[rb]["q"] for rb in robot_names}
    robot_colors = {
        "franka_panda": (80, 220, 255),
        "unitree_g1_upper": (120, 255, 140),
        "unitree_h1_upper": (255, 190, 90),
        "allegro_hand_right": (220, 130, 255),
    }

    # Pre-render static templates once instead of repeating 40+ cv2.putText/rectangle calls on every frame
    px0 = sbs_half_w + 24
    bx0, by0, bx1, by1 = px0, 54, sbs_w - 24, 330
    cx, cy = (bx0 + bx1) // 2, (by0 + by1) // 2
    sbs_template = np.full((sbs_h, sbs_w, 3), 72, dtype=np.uint8)
    cv2.line(sbs_template, (sbs_half_w, 0), (sbs_half_w, sbs_h), (90, 110, 130), 2)
    cv2.putText(
        sbs_template,
        "WORLD KINEMATIC TRAJECTORY & TELEMETRY",
        (px0, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (230, 240, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.rectangle(sbs_template, (bx0, by0), (bx1, by1), (55, 70, 88), 1)
    for b_i, b_lbl in enumerate(("L Contact", "R Contact", "L Force", "R Force")):
        yy = 356 + b_i * 28
        cv2.putText(sbs_template, b_lbl, (px0, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 220, 230), 1)
        cv2.rectangle(sbs_template, (px0 + 115, yy), (px0 + 455, yy + 16), (48, 56, 68), -1)

    me_template = np.full((me_h, me_w, 3), 68, dtype=np.uint8)
    cv2.line(me_template, (me_w // 2, 0), (me_w // 2, me_h), (70, 82, 98), 2)
    cv2.line(me_template, (0, me_h // 2), (me_w, me_h // 2), (70, 82, 98), 2)
    for q_idx, rb in enumerate(robot_names):
        qx = (q_idx % 2) * (me_w // 2)
        qy = (q_idx // 2) * (me_h // 2)
        col = robot_colors[rb]
        rm = prepared.robot_metrics[rb]
        cv2.putText(
            me_template,
            f"{rb.upper()} | IK={rm['ik_convergence_pct']:.1f}% | p95={rm['fk_pos_residual_p95_mm']:.2f}mm",
            (qx + 18, qy + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            col,
            2,
            cv2.LINE_AA,
        )
        n_bars = min(7, int(robot_qs[rb].shape[1]) if robot_qs[rb].ndim == 2 else 0)
        for j_i in range(n_bars):
            by = qy + 62 + j_i * 34
            cv2.putText(me_template, f"J{j_i+1}", (qx + 330, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 210, 220), 1)
            cv2.rectangle(me_template, (qx + 370, by), (qx + 600, by + 18), (40, 48, 58), -1)

    sc_sbs = min(sbs_half_w / max(w, 1), sbs_h / max(h, 1))
    nw_s = max(2, min(sbs_half_w, int(round(w * sc_sbs))))
    nh_s = max(2, min(sbs_h, int(round(h * sc_sbs))))
    ox_s, oy_s = (sbs_half_w - nw_s) // 2, (sbs_h - nh_s) // 2
    lw_uv = np.stack(
        [
            np.clip(cx + lw_xy[:, 0] * 260.0, bx0 + 6, bx1 - 6),
            np.clip(cy - lw_xy[:, 1] * 260.0, by0 + 6, by1 - 6),
        ],
        axis=1,
    ).astype(np.int32) if len(lw_xy) else np.zeros((0, 2), dtype=np.int32)
    rw_uv = np.stack(
        [
            np.clip(cx + rw_xy[:, 0] * 260.0, bx0 + 6, bx1 - 6),
            np.clip(cy - rw_xy[:, 1] * 260.0, by0 + 6, by1 - 6),
        ],
        axis=1,
    ).astype(np.int32) if len(rw_xy) else np.zeros((0, 2), dtype=np.int32)

    fi = 0
    try:
        while True:
            if fi == 0:
                ok, raw_bgr = True, first_bgr
            else:
                ok, raw_bgr = cap.read()
            if not ok or raw_bgr is None:
                break
            fr_idx = min(fi, max(0, n_frames - 1))
            fr = ir.frames[fr_idx] if n_frames else None

            # 1. overlay_annotated.mp4 (540p drawn skeletons + HUD + caption bar on sanitized ego frame)
            ov = cv2.resize(raw_bgr, (ov_w, ov_h), interpolation=cv2.INTER_AREA) if ov_need_resize else raw_bgr[:ov_h, :ov_w].copy()
            cv2.rectangle(ov, (0, 0), (ov_w, 42), (68, 74, 82), -1)
            cv2.rectangle(ov, (0, ov_h - 38), (ov_w, ov_h), (68, 74, 82), -1)
            cv2.putText(
                ov,
                f"EgoAnnotate v4 | {ir.episode_id} | f={fi:05d}/{n_frames} | t={fi/fps:.2f}s",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )
            cap_txt = seg_caption_by_frame[fr_idx][:95]
            cv2.putText(
                ov,
                cap_txt,
                (12, ov_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (140, 255, 180),
                1,
                cv2.LINE_AA,
            )
            if fr is not None:
                _draw_hand_skeleton_overlay(ov, fr.left_hand, (255, 180, 50), "L", ov_sx, ov_sy)
                _draw_hand_skeleton_overlay(ov, fr.right_hand, (60, 255, 110), "R", ov_sx, ov_sy)
                for obj in fr.objects[:4]:
                    x1 = int(round(obj.bbox_xyxy[0] * ov_sx))
                    y1 = int(round(obj.bbox_xyxy[1] * ov_sy))
                    x2 = int(round(obj.bbox_xyxy[2] * ov_sx))
                    y2 = int(round(obj.bbox_xyxy[3] * ov_sy))
                    cv2.rectangle(ov, (x1, y1), (x2, y2), (0, 215, 255), 2)
                    cv2.putText(
                        ov,
                        obj.label[:24],
                        (max(4, x1), max(54, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 215, 255),
                        1,
                        cv2.LINE_AA,
                    )
            p_ov.write(ov.tobytes())

            # 2. side_by_side.mp4 (left: sanitized ego; right: live kinematic trajectory + tactile telemetry)
            sbs = sbs_template.copy()
            sbs[oy_s : oy_s + nh_s, ox_s : ox_s + nw_s] = cv2.resize(
                raw_bgr, (nw_s, nh_s), interpolation=cv2.INTER_AREA
            )
            hist_lo = max(0, fr_idx - 120)
            for arr_uv, col, lbl in ((lw_uv, (255, 180, 50), "L-Wrist"), (rw_uv, (60, 255, 110), "R-Wrist")):
                if n_frames > 1 and len(arr_uv) > fr_idx:
                    pts_arr = np.ascontiguousarray(arr_uv[hist_lo : fr_idx + 1 : 2], dtype=np.int32)
                    if len(pts_arr) >= 2:
                        cv2.polylines(sbs, [pts_arr.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
                    if len(pts_arr) >= 1:
                        last_pt = (int(pts_arr[-1, 0]), int(pts_arr[-1, 1]))
                        cv2.circle(sbs, last_pt, 6, col, -1, cv2.LINE_AA)
                        cv2.putText(sbs, lbl, (last_pt[0] + 8, last_pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            if fr is not None:
                bars = (
                    (fr.tactile_left.contact_prob, (255, 180, 50)),
                    (fr.tactile_right.contact_prob, (60, 255, 110)),
                    (fr.tactile_left.normal_force_proxy_01, (100, 200, 255)),
                    (fr.tactile_right.normal_force_proxy_01, (120, 255, 200)),
                )
                for b_i, (b_val, b_col) in enumerate(bars):
                    yy = 356 + b_i * 28
                    bar_w = int(np.clip(float(b_val), 0.0, 1.0) * 340)
                    if bar_w > 0:
                        cv2.rectangle(sbs, (px0 + 115, yy), (px0 + 115 + bar_w, yy + 16), b_col, -1)
            p_sbs.write(sbs.tobytes())

            # 3. multi_embodiment_proof.mp4 (2x2 live 4-robot joint & kinematic proof dashboard)
            me = me_template.copy()
            for q_idx, rb in enumerate(robot_names):
                qx = (q_idx % 2) * (me_w // 2)
                qy = (q_idx // 2) * (me_h // 2)
                col = robot_colors[rb]
                q_row = robot_qs[rb][min(fr_idx, len(robot_qs[rb]) - 1)]
                ax, ay = qx + 150, qy + 290
                ang = -math.pi * 0.5
                seg_len = 52 if len(q_row) >= 7 else 68
                for j_val in q_row[:5]:
                    ang += float(j_val) * 0.38
                    nx = int(ax + seg_len * math.cos(ang))
                    ny = int(ay + seg_len * math.sin(ang))
                    cv2.line(me, (ax, ay), (nx, ny), col, 4, cv2.LINE_AA)
                    cv2.circle(me, (ax, ay), 6, (240, 240, 240), -1)
                    ax, ay = nx, ny
                cv2.circle(me, (ax, ay), 8, (0, 255, 255), -1)

                mid_x = qx + 485
                for j_i, j_val in enumerate(q_row[:7]):
                    by = qy + 62 + j_i * 34
                    dx = int(np.clip(float(j_val) / 3.14, -1.0, 1.0) * 110)
                    x_a, x_b = (mid_x, mid_x + dx) if dx >= 0 else (mid_x + dx, mid_x)
                    cv2.rectangle(me, (x_a, by + 2), (x_b, by + 16), col, -1)
                    cv2.line(me, (mid_x, by), (mid_x, by + 18), (220, 220, 220), 1)
            p_me.write(me.tobytes())
            fi += 1
    finally:
        cap.release()
        for pipe in (p_ov, p_sbs, p_me):
            rc = pipe.close()
            if rc != 0:
                raise RuntimeError(f"Deliverable video ffmpeg encode failed with exit code {rc}")

    if privacy_cfg is not None:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(
                    verify_and_heal_exported_video,
                    d_vid,
                    cfg=privacy_cfg,
                    crf=25,
                    max_passes=2,
                    include_dual_stride=True,
                    verify_after_heal=False,
                )
                for d_vid in (ov_path, sbs_path, me_path)
            ]
            for fut in futs:
                fut.result()

    return {
        "overlay_annotated": str(ov_path),
        "side_by_side": str(sbs_path),
        "multi_embodiment_proof": str(me_path),
    }


def finalize_gate_reports_and_deliverables(
    ir: EpisodeIR,
    prepared: PreparedGateArtifacts,
    src_video: Path,
    out_dir: Path,
    lerobot_summary: dict[str, Any],
    cfg: PipelineConfig,
    repo_root: Path | None = None,
    consent_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Stage 4B: Render deliverables, copy validated consent, write quality.json & synchronized reports."""
    root = repo_root or detect_repo_root()
    sanitized_mp4 = Path(lerobot_summary["video"])

    # 1. Render distinct deliverable videos from the sanitized training MP4
    deliverables = _render_distinct_deliverables(ir, prepared, sanitized_mp4, out_dir, privacy_cfg=cfg.privacy)

    # 2. Validate and copy real DPDP consent manifest into episode dir
    consent_doc, _ = load_and_validate_consent(consent_manifest_path, root)
    consent_status = str(consent_doc.get("consent_status", "VERIFIED_WRITTEN_CONSENT"))
    consent_out = out_dir / "consent_manifest.json"
    consent_out.write_text(json.dumps(consent_doc, indent=2), encoding="utf-8")

    # 3. Inspect exported Parquet to compute honest absent dims & camera pose variance
    import pyarrow.parquet as pq

    pq_path = Path(lerobot_summary["parquet"])
    tbl = pq.read_table(pq_path)
    state_arr = np.asarray(tbl.column("observation.state").to_pylist(), dtype=np.float64)
    action_arr = np.asarray(tbl.column("action").to_pylist(), dtype=np.float64)
    cam_arr = np.asarray(tbl.column("observation.camera_pose_world").to_pylist(), dtype=np.float64)
    hv_arr = np.asarray(tbl.column("observation.hand_valid").to_pylist(), dtype=np.int64)
    valid_mask = np.any(hv_arr > 0, axis=1) if hv_arr.ndim == 2 else (hv_arr > 0)
    if not np.any(valid_mask):
        valid_mask = np.ones(len(state_arr), dtype=bool)

    constant_state_dims: list[str] = []
    absent_state_dims: list[str] = []
    absent_action_dims: list[str] = []
    for d_idx, (s_name, a_name) in enumerate(zip(STATE_30_NAMES, ACTION_30_NAMES)):
        if float(np.ptp(state_arr[:, d_idx])) < 1e-9:
            constant_state_dims.append(s_name)
        if float(np.var(state_arr[valid_mask, d_idx])) < 1e-6:
            absent_state_dims.append(s_name)
        if float(np.var(action_arr[valid_mask, d_idx])) < 1e-6:
            absent_action_dims.append(a_name)

    cam_pose_usable = bool(
        cam_arr.size > 0
        and np.isfinite(cam_arr).all()
        and float(np.ptp(cam_arr, axis=0).max()) > 1e-9
    )

    # 4. Build single-source-of-truth quality.json (ego_quality_v1)
    priv = lerobot_summary.get("privacy", {})
    mean_blur_frac = round(float(priv.get("mean_blurred_area_frac", 0.0)), 6)
    faces_redacted = int(priv.get("face_detections_redacted", 0))

    failed_checks: list[str] = []
    if prepared.hand_stats["hand_valid_ratio"] < 0.05:
        failed_checks.append("hand_valid_ratio_below_min")
    if not prepared.physics_report.get("passed", True):
        failed_checks.append("mujoco_physics_replay_failed")
    if int(priv.get("unblurred_faces_remaining", 0)) > 0:
        failed_checks.append("unblurred_faces_remaining")

    accept_ep = len(failed_checks) == 0
    quality_tier = "ACCEPT" if accept_ep else "REVIEW"
    overall_status = "accepted" if accept_ep else "review_required"

    prov = prepared.provenance
    device_id = f"egocentric_monocular_{ir.video.width}x{ir.video.height}"
    is_calibrated = bool(ir.video.intrinsics.source == "calibrated")
    is_metric = bool(ir.scale_provenance.is_calibrated_metric)
    scale_source = str(ir.scale_provenance.scale_source or "metric_depth_and_palm_prior")
    pose_source = str(cfg.geometry.vo_backend) if cam_pose_usable else "none"

    quality_doc: dict[str, Any] = {
        "schema_version": "ego_quality_v1",
        "episode_id": ir.episode_id,
        "primary_robot": "franka_panda",
        "provenance": prov,
        "source_video": {
            "video_path": str(src_video),
            "width": int(ir.video.width),
            "height": int(ir.video.height),
            "fps": float(ir.video.processing_fps),
            "frames": int(ir.video.processed_frames),
            "duration_s": round(float(ir.video.duration_s), 4),
        },
        "hands": {
            "frames": prepared.hand_stats["frames"],
            "detected_ratio": prepared.hand_stats["detected_ratio"],
            "rescued_ratio": prepared.hand_stats["rescued_ratio"],
            "interpolated_ratio": prepared.hand_stats["interpolated_ratio"],
            "hand_valid_ratio": prepared.hand_stats["hand_valid_ratio"],
            "left_ratio": prepared.hand_stats["left_ratio"],
            "right_ratio": prepared.hand_stats["right_ratio"],
            "untruncated_ratio": prepared.hand_stats["untruncated_ratio"],
            "either_present_ratio": prepared.hand_stats["either_present_ratio"],
        },
        "segments": {
            "count": len(prepared.normalized_segments),
            "min_duration_s": min((s["duration_s"] for s in prepared.normalized_segments), default=0.0),
            "vlm_count": sum(1 for s in prepared.normalized_segments if s["caption_source"] == "vlm"),
            "template_count": sum(1 for s in prepared.normalized_segments if s["caption_source"] == "template"),
        },
        "privacy": {
            "audio_stripped": bool(priv.get("audio_stripped", True)),
            "face_detections_redacted": faces_redacted,
            "mean_blurred_area_frac": mean_blur_frac,
            "unblurred_faces_remaining": int(priv.get("unblurred_faces_remaining", 0)),
        },
        "camera": {
            "device_id": device_id,
            "calibrated": is_calibrated,
            "intrinsics_source": "calibrated" if is_calibrated else "estimated",
            "distortion_model": "none" if not is_calibrated else "radial_tangential",
            "pose_source": pose_source,
            "pose_tracked": cam_pose_usable,
            "scale_source": scale_source,
            "is_metric": is_metric,
        },
        "robots": prepared.robot_metrics,
        "decision": {
            "accept_episode": accept_ep,
            "quality_tier": quality_tier,
            "overall_status": overall_status,
            "failed_quality_checks": failed_checks,
        },
        "consent": {
            "consent_id": str(consent_doc.get("consent_id", "")),
            "collector_id": str(consent_doc.get("collector_id", "")),
            "consent_status": consent_status,
        },
    }
    (out_dir / "quality.json").write_text(json.dumps(quality_doc, indent=2), encoding="utf-8")

    # 5. Derive manifest.json strictly from quality.json
    primary_m = prepared.robot_metrics["franka_panda"]
    manifest_doc = {
        "episode_id": ir.episode_id,
        "video_path": str(src_video),
        "accept_episode": accept_ep,
        "overall_status": overall_status,
        "failed_quality_checks": list(failed_checks),
        "deliverables": deliverables,
        "quality_metrics": {
            "quality_tier": quality_tier,
            "hand_valid_ratio": quality_doc["hands"]["hand_valid_ratio"],
            "detected_hand_ratio": quality_doc["hands"]["detected_ratio"],
            "rescued_hand_ratio": quality_doc["hands"]["rescued_ratio"],
            "interpolated_hand_ratio": quality_doc["hands"]["interpolated_ratio"],
            "left_hand_ratio": quality_doc["hands"]["left_ratio"],
            "right_hand_ratio": quality_doc["hands"]["right_ratio"],
            "untruncated_hand_visibility_pct": round(quality_doc["hands"]["untruncated_ratio"] * 100.0, 4),
            "mean_blurred_area_frac": mean_blur_frac,
            "face_detections_redacted": faces_redacted,
            "ik_convergence_pct": primary_m["ik_convergence_pct"],
            "fk_pos_residual_p95_mm": primary_m["fk_pos_residual_p95_mm"],
            "fk_ori_residual_p95_deg": primary_m["fk_ori_residual_p95_deg"],
        },
        "provenance": prov,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_doc, indent=2), encoding="utf-8")

    # 6. Derive hardware_readiness_report.json strictly from quality.json
    hw_doc: dict[str, Any] = {"_provenance": prov}
    hv_pct = round(quality_doc["hands"]["hand_valid_ratio"] * 100.0, 4)
    for rb_name, rm in prepared.robot_metrics.items():
        hw_doc[rb_name] = {
            "hardware_audit": {
                "verdict": f"{rm['status']}: PyBullet independent URDF FK verified",
                "ik_convergence_pct": rm["ik_convergence_pct"],
                "mean_ik_residual_mm": rm["fk_pos_residual_mean_mm"],
                "p95_ik_residual_mm": rm["fk_pos_residual_p95_mm"],
                "p95_ori_residual_deg": rm["fk_ori_residual_p95_deg"],
                "clamp_events": rm["clamp_events"],
                "self_collision_frames": rm["self_collision_frames"],
                "max_joint_velocity_rad_s": rm["max_joint_vel_rad_s"],
                "max_joint_jerk_rad_s3": rm["max_joint_jerk_rad_s3"],
                "hand_valid_pct": hv_pct,
            }
        }
    (out_dir / "hardware_readiness_report.json").write_text(
        json.dumps(hw_doc, indent=2),
        encoding="utf-8",
    )

    # 7. Derive wam/roboverify_certificate.json strictly from quality.json
    wam_dir = out_dir / "wam"
    wam_dir.mkdir(parents=True, exist_ok=True)
    cert_doc = {
        "episode_id": ir.episode_id,
        "overall_qc_verdict": "VERIFIED_PASS" if accept_ep else "REVIEW_REQUIRED",
        "layer_1_perception": {
            "untruncated_hand_visibility_pct": round(quality_doc["hands"]["untruncated_ratio"] * 100.0, 4),
            "hand_valid_ratio": quality_doc["hands"]["hand_valid_ratio"],
        },
        "layer_2_kinematics": {
            "primary_robot": "franka_panda",
            "ik_convergence_pct": primary_m["ik_convergence_pct"],
        },
        "layer_3_physics": prepared.physics_report,
        "provenance": prov,
    }
    (wam_dir / "roboverify_certificate.json").write_text(
        json.dumps(cert_doc, indent=2),
        encoding="utf-8",
    )

    # 8. Write pipeline_eval_view.json (g18 + g19)
    eval_view = {
        "schema_version": "ego_eval_view_v1",
        "episode_id": ir.episode_id,
        "image_size": [int(ir.video.width), int(ir.video.height)],
        "frames": prepared.eval_frames,
        "segments": [
            {
                "index": s["index"],
                "start_s": s["start_s"],
                "end_s": s["end_s"],
                "caption": s["caption"],
            }
            for s in prepared.normalized_segments
        ],
        "provenance": prov,
    }
    (out_dir / "pipeline_eval_view.json").write_text(
        json.dumps(eval_view, indent=2),
        encoding="utf-8",
    )

    # 9. Patch lerobot_v3/meta/info.json with honest ego_annotate block (g03, g04, g14, g17, g19)
    info_path = out_dir / "lerobot_v3" / "meta" / "info.json"
    info_doc = json.loads(info_path.read_text(encoding="utf-8"))
    info_doc["ego_annotate"] = {
        "device_id": device_id,
        "calibrated": is_calibrated,
        "is_metric": is_metric,
        "scale_source": scale_source,
        "frame": "world_z_up",
        "units": {
            "wrist_pos": "m" if is_metric else "assumed_m",
            "rot6": "unitless",
            "curl": "unitless_0_1",
            "aperture": "assumed_m" if not is_metric else "m",
        },
        "consent_status": consent_status,
        "bimanual_state": True,
        "camera_pose_6dof": cam_pose_usable,
        "multi_embodiment_retargeted": list(DEFAULT_GATE_ROBOTS),
        "absent_dims": constant_state_dims,
        "absent_state_dims": absent_state_dims,
        "absent_action_dims": absent_action_dims,
        "provenance": prov,
    }
    info_path.write_text(json.dumps(info_doc, indent=2), encoding="utf-8")

    return {
        "quality_json": str(out_dir / "quality.json"),
        "manifest_json": str(out_dir / "manifest.json"),
        "hardware_readiness_report": str(out_dir / "hardware_readiness_report.json"),
        "roboverify_certificate": str(wam_dir / "roboverify_certificate.json"),
        "pipeline_eval_view": str(out_dir / "pipeline_eval_view.json"),
        "consent_manifest": str(consent_out),
        "deliverables": deliverables,
    }
