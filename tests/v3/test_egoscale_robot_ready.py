"""Signal-level verification for portable Franka URDF & EgoScale robot-readiness upgrades."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from src.egoannotate.retargeting_v3 import _map_dexterous_hand_joints
from src.egoannotate.robot_contracts import compute_chunk_relative_se3_actions
from src.egoannotate.schemas import CameraWorldPose, FrameAnnotation, HandState


def _make_frame(idx: int, pos_l: list[float], quat_l: list[float], detected: bool = True, curl: float = 0.4) -> FrameAnnotation:
    rot = Rotation.from_quat(quat_l).as_matrix()
    r6 = np.concatenate([rot[:, 0], rot[:, 1]]).tolist()
    lh = HandState(
        handedness="left",
        detected=detected,
        wrist_pos_world_m=pos_l,
        wrist_quat_xyzw_world=quat_l,
        wrist_rot6d_world=r6,
        finger_curls_5d=[curl] * 5,
    )
    rh = HandState(
        handedness="right",
        detected=detected,
        wrist_pos_world_m=[pos_l[0], -pos_l[1], pos_l[2]],
        wrist_quat_xyzw_world=quat_l,
        wrist_rot6d_world=r6,
        finger_curls_5d=[curl * 0.8] * 5,
    )
    return FrameAnnotation(
        frame_idx=idx,
        timestamp_s=idx / 30.0,
        camera_pose=CameraWorldPose(pos_world_m=[0.0, 0.0, 1.5], quat_xyzw_world=[0.0, 0.0, 0.0, 1.0], tracking_ok=True),
        left_hand=lh,
        right_hand=rh,
    )


def test_chunk_relative_se3_is_invariant_to_global_world_drift() -> None:
    """EgoScale property: applying an arbitrary SE(3) rigid drift to world poses leaves chunk-relative actions unchanged."""
    frames_a: list[FrameAnnotation] = []
    frames_b: list[FrameAnnotation] = []
    drift_r = Rotation.from_euler("xyz", [0.42, -0.31, 0.77]).as_matrix()
    drift_t = np.array([3.5, -1.8, 0.9], dtype=np.float64)

    for i in range(32):
        p = np.array([0.2 + 0.01 * i, 0.1 * np.sin(0.2 * i), 0.8 + 0.05 * np.cos(0.15 * i)], dtype=np.float64)
        r = Rotation.from_euler("xyz", [0.05 * i, -0.02 * i, 0.03 * i]).as_matrix()
        qa = Rotation.from_matrix(r).as_quat().tolist()
        frames_a.append(_make_frame(i, p.tolist(), qa))

        p_drifted = drift_r @ p + drift_t
        r_drifted = drift_r @ r
        qb = Rotation.from_matrix(r_drifted).as_quat().tolist()
        frames_b.append(_make_frame(i, p_drifted.tolist(), qb))

    act_a = compute_chunk_relative_se3_actions(frames_a, chunk_horizon=16)
    act_b = compute_chunk_relative_se3_actions(frames_b, chunk_horizon=16)
    assert act_a.shape == (32, 18)
    assert float(np.max(np.abs(act_a[:, :9] - act_b[:, :9]))) < 1e-4
    assert float(np.var(act_a[:, :3])) > 1e-5


def test_dexterous_hand_interpolates_dropouts_without_zero_snap() -> None:
    """Brief hand occlusions must interpolate smoothly instead of snapping joints to 0."""
    frames = [_make_frame(i, [0.3, 0.1, 0.8], [0.0, 0.0, 0.0, 1.0], detected=(i not in (5, 6, 7)), curl=0.65) for i in range(15)]
    names, q_mat = _map_dexterous_hand_joints(frames, sides=["left", "right"], joints_per_hand=22, lower_rad=-0.2, upper_rad=1.65)
    assert len(names) == 44
    assert q_mat.shape == (15, 44)
    assert float(np.min(q_mat[5:8, 0])) > 0.35
    assert float(np.max(q_mat)) <= 1.65 + 1e-5
    assert float(np.min(q_mat)) >= -0.20 - 1e-5


def test_vendored_franka_urdf_exists_and_is_portable() -> None:
    urdf = Path("urdfs/franka_panda_pybullet.urdf")
    assert urdf.exists()
    txt = urdf.read_text(encoding="utf-8")
    assert "panda_joint1" in txt and "panda_link8" in txt
    assert "/tmp/" not in txt and "site-packages" not in txt
