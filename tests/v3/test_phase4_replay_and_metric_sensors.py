"""Phase 4 tests: Metric depth/IMU fusion, exact-clock physics, dual-arm/multi-TCP checks, jitter & 6-DoF warp."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.egoannotate.metric_sensors import (
    apply_hardware_imu_gravity_alignment,
    discover_video_sensor_sidecars,
    fuse_metric_depth_stream,
)
from src.egoannotate.replay_controller import (
    _validate_embodiment_with_dual_arm_support,
    resample_c2_controller_trajectory,
    validate_trajectory_physics_replay,
)
from src.egoannotate.schemas import (
    CameraWorldPose,
    FrameAnnotation,
    HandState,
    ScaleProvenance,
)


def _make_dummy_frames(n: int = 30) -> tuple[list[FrameAnnotation], ScaleProvenance]:
    frames: list[FrameAnnotation] = []
    for i in range(n):
        rh = HandState(
            detected=True,
            handedness="right",
            confidence=0.95,
            landmarks_2d_px=[[160.0, 120.0]] * 21,
            landmarks_3d_cam_m=[[0.0, 0.0, 0.50]] * 21,
            landmarks_3d_world_m=[[0.50, 0.0, 0.0]] * 21,
            wrist_pos_cam_m=[0.0, 0.0, 0.50],
            wrist_pos_world_m=[0.50, 0.0, 0.0],
            wrist_quat_xyzw_world=[0.0, 0.0, 0.0, 1.0],
            wrist_rot6d_world=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            wrist_vel_world_mps=[0.0, 0.0, 0.0],
            fingertips_world_m=[[0.52, 0.0, 0.0]] * 5,
        )
        frames.append(
            FrameAnnotation(
                frame_idx=i,
                timestamp_s=round(i / 30.0, 6),
                camera_pose=CameraWorldPose(
                    pos_world_m=[0.0, 0.0, 0.50],
                    quat_xyzw_world=[0.0, 0.0, 0.0, 1.0],
                ),
                right_hand=rh,
            )
        )
    prov = ScaleProvenance(
        scale_meters_per_unit=1.0,
        scale_source="anthropometric_palm_prior_only",
        depth_provenance="estimated_metric_monocular",
        is_calibrated_metric=False,
        scale_uncertainty_pct=12.0,
    )
    return frames, prov


def test_metric_depth_imu_fusion_and_sidecar_discovery(tmp_path: Path) -> None:
    frames, prov = _make_dummy_frames(20)
    vp = tmp_path / "demo_clip.mp4"
    vp.write_bytes(b"")
    assert all(v is None for v in discover_video_sensor_sidecars(vp).values())

    cal_p = tmp_path / "demo_clip.calib.yaml"
    cal_p.write_text(yaml.safe_dump({"fx": 280.0, "fy": 280.0}), encoding="utf-8")
    depth_p = tmp_path / "demo_clip.depth.npz"
    np.savez_compressed(depth_p, depth=np.full((20, 240, 320), 0.75, dtype=np.float32))
    imu_p = tmp_path / "demo_clip.imu.csv"
    ang = np.radians(15.0)
    with imu_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_s", "ax", "ay", "az"])
        for i in range(20):
            w.writerow([round(i / 30.0, 5), round(9.81 * np.sin(ang), 6), 0.0, round(9.81 * np.cos(ang), 6)])
    tac_p = tmp_path / "demo_clip.tactile.csv"
    tac_p.write_text("timestamp_s,force_n\n0.0,1.0\n", encoding="utf-8")

    found = discover_video_sensor_sidecars(vp)
    assert found["calibration_yaml"] == str(cal_p)
    assert found["metric_depth_path"] == str(depth_p)
    assert found["imu_path"] == str(imu_p)
    assert found["external_tactile_path"] == str(tac_p)

    info_d = fuse_metric_depth_stream(frames, prov, depth_p, has_calibrated_intrinsics=True)
    assert info_d["is_calibrated_metric"] is True
    assert abs(info_d["scale_factor_applied"] - 1.5) < 1e-3
    assert abs(frames[0].right_hand.wrist_pos_world_m[0] - 0.75) < 1e-3

    info_i = apply_hardware_imu_gravity_alignment(frames, prov, imu_p)
    assert info_i["gravity_aligned"] is True
    assert abs(info_i["tilt_corrected_deg"] - 15.0) < 0.1
    assert abs(float(np.linalg.norm(frames[0].right_hand.wrist_pos_world_m)) - 0.75) < 1e-3


def test_c2_spline_smooth_and_clamped_modes() -> None:
    t = np.linspace(0.0, 1.0, 31)
    q = np.stack([0.3 * np.sin(np.pi * t), 0.2 * np.cos(np.pi * t)], axis=1)
    t_nk, q_nk, _, qdd_nk, qddd_nk = resample_c2_controller_trajectory(t, q, control_hz=100.0)
    assert len(t_nk) == 101
    assert np.all(np.isfinite(q_nk)) and float(np.max(np.abs(qdd_nk))) < 5.0 and float(np.max(np.abs(qddd_nk))) < 30.0
    t_cl, q_cl, qd_cl, qdd_cl, qddd_cl = resample_c2_controller_trajectory(
        t, q, control_hz=100.0, clamp_endpoints=True
    )
    assert len(t_cl) == 101
    assert np.all(np.isfinite(q_cl)) and np.all(np.isfinite(qdd_cl)) and np.all(np.isfinite(qddd_cl))
    assert float(np.max(np.abs(qd_cl[0]))) < 1e-6
    assert float(np.max(np.abs(qd_cl[-1]))) < 1e-6


@pytest.mark.parametrize(
    ("emb_name", "urdf_rel", "table_z"),
    [
        ("franka_panda", "configs/embodiments_v3/urdfs/franka_panda_7dof.urdf", 0.0),
        ("unitree_g1_upper", "configs/embodiments_v3/urdfs/unitree_g1_dual_7dof.urdf", -0.35),
        ("unitree_h1_upper", "configs/embodiments_v3/urdfs/unitree_h1_dual_7dof.urdf", -0.35),
    ],
)
def test_exact_clock_physics_replay_all_robots(emb_name: str, urdf_rel: str, table_z: float) -> None:
    urdf_p = Path(urdf_rel)
    assert urdf_p.exists()
    import pybullet as pb

    cid = pb.connect(pb.DIRECT)
    try:
        body = pb.loadURDF(str(urdf_p), useFixedBase=True, physicsClientId=cid)
        names, mids = [], []
        for jid in range(pb.getNumJoints(body, physicsClientId=cid)):
            info = pb.getJointInfo(body, jid, physicsClientId=cid)
            if info[2] in (pb.JOINT_REVOLUTE, pb.JOINT_PRISMATIC):
                names.append(info[1].decode("utf-8"))
                mids.append(0.5 * (float(info[8]) + float(info[9])))
    finally:
        pb.disconnect(cid)

    # Smooth motion + realistic 30 Hz hand-perception micro-jitter (~0.004 rad)
    rng = np.random.default_rng(123)
    t = np.linspace(0.0, 1.2, 37)
    q = np.zeros((len(t), len(names)), dtype=np.float64)
    for j, mid in enumerate(mids):
        q[:, j] = mid + 0.12 * np.sin(2.0 * np.pi * t / 1.2) + rng.normal(0.0, 0.004, size=len(t))

    res_hw = validate_trajectory_physics_replay(
        emb_name=emb_name,
        urdf_path=urdf_p,
        timestamps_s=t,
        joint_names=names,
        qpos=q,
        is_calibrated_metric=True,
        scale_uncertainty_pct=1.8,
        control_hz=100.0,
        table_z_m=table_z,
    )
    # Exact clock invariant: substeps / sim_hz == 1.0 / control_hz (zero time dilation)
    assert abs((res_hw["substeps_per_control_tick"] / res_hw["sim_hz"]) - (1.0 / res_hw["control_hz"])) < 1e-9
    assert res_hw["sim_replay_ready"] is True, res_hw["replay_blockers"]
    assert res_hw["hardware_replay_ready"] is True, res_hw["replay_blockers"]
    assert res_hw["metrics"]["peak_velocity_ratio"] > 0.05
    assert res_hw["metrics"]["mean_tracking_error_deg"] < 2.0
    assert res_hw["metrics"]["self_collision_steps"] == 0
    if "unitree" in emb_name:
        assert "left_hand_tcp" in res_hw["checked_tcp_links"]
        assert "right_hand_tcp" in res_hw["checked_tcp_links"]

    # Negative control: uncalibrated monocular MUST fail closed for hardware execution
    res_mono = validate_trajectory_physics_replay(
        emb_name=emb_name,
        urdf_path=urdf_p,
        timestamps_s=t,
        joint_names=names,
        qpos=q,
        is_calibrated_metric=False,
        scale_uncertainty_pct=12.0,
        control_hz=100.0,
        table_z_m=table_z,
    )
    assert res_mono["sim_replay_ready"] is True
    assert res_mono["hardware_replay_ready"] is False
    assert "uncalibrated_monocular_scale" in res_mono["replay_blockers"]


def test_dual_arm_franka_validates_both_arms_independently() -> None:
    spec = yaml.safe_load(Path("configs/embodiments_v3/dual_arm_franka.yaml").read_text(encoding="utf-8"))
    urdf_p = Path("configs/embodiments_v3/urdfs/franka_panda_7dof.urdf")
    t = np.linspace(0.0, 1.0, 31)
    jnames = [f"left_panda_joint{i}" for i in range(1, 8)] + [f"right_panda_joint{i}" for i in range(1, 8)]
    q = np.zeros((len(t), 14), dtype=np.float64)
    q[:, 3] = -1.5 + 0.1 * np.sin(2.0 * np.pi * t)
    q[:, 10] = -1.5 - 0.1 * np.sin(2.0 * np.pi * t)

    res_ok = _validate_embodiment_with_dual_arm_support(
        emb_name="dual_arm_franka",
        spec=spec,
        urdf_path=urdf_p,
        timestamps_s=t,
        joint_names=jnames,
        qpos=q,
        is_calibrated_metric=True,
        scale_uncertainty_pct=1.5,
        control_hz=100.0,
        table_z_m=0.0,
    )
    assert res_ok["validated_arms"] == ["left", "right"]
    assert res_ok["matched_joints"] == 14
    assert res_ok["hardware_replay_ready"] is True, res_ok["replay_blockers"]

    # Inject violent teleport ONLY into the right arm -> MUST be caught (proving right arm is validated)
    q_bad = q.copy()
    q_bad[15:, 8] = 1.7
    res_bad = _validate_embodiment_with_dual_arm_support(
        emb_name="dual_arm_franka",
        spec=spec,
        urdf_path=urdf_p,
        timestamps_s=t,
        joint_names=jnames,
        qpos=q_bad,
        is_calibrated_metric=True,
        scale_uncertainty_pct=1.5,
        control_hz=100.0,
        table_z_m=0.0,
    )
    assert res_bad["sim_replay_ready"] is False
    assert res_bad["hardware_replay_ready"] is False


def test_g1_left_arm_only_table_collision_is_caught() -> None:
    urdf_p = Path("configs/embodiments_v3/urdfs/unitree_g1_dual_7dof.urdf")
    t = np.linspace(0.0, 0.5, 16)
    jnames = [
        "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow_pitch",
        "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
        "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow_pitch",
        "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
    ]
    q = np.zeros((len(t), 14), dtype=np.float64)
    # Left arm hangs straight down (z ~ -0.28 m); right arm raised high above z=0.20 m
    q[:, 0] = 0.0
    q[:, 3] = -0.15
    q[:, 7] = -1.6
    q[:, 10] = -1.4
    res = validate_trajectory_physics_replay(
        emb_name="unitree_g1_upper",
        urdf_path=urdf_p,
        timestamps_s=t,
        joint_names=jnames,
        qpos=q,
        is_calibrated_metric=True,
        scale_uncertainty_pct=1.5,
        control_hz=100.0,
        table_z_m=-0.10,
    )
    assert res["metrics"]["table_violation_steps"] > 0
    assert any("table_clearance_violations" in b for b in res["replay_blockers"])


def test_240hz_physics_rejects_violent_infeasible_motion() -> None:
    urdf_p = Path("configs/embodiments_v3/urdfs/franka_panda_7dof.urdf")
    names = [f"panda_joint{i}" for i in range(1, 8)]
    t = np.linspace(0.0, 0.5, 16)
    q = np.zeros((len(t), 7), dtype=np.float64)
    q[:, 3] = -1.5
    q[7:, 1] = 1.6
    res = validate_trajectory_physics_replay(
        emb_name="franka_panda",
        urdf_path=urdf_p,
        timestamps_s=t,
        joint_names=names,
        qpos=q,
        is_calibrated_metric=True,
        scale_uncertainty_pct=1.5,
        control_hz=100.0,
    )
    assert res["sim_replay_ready"] is False
    assert res["hardware_replay_ready"] is False
    assert any("velocity_limit_exceeded" in b or "jerk_limit_exceeded" in b for b in res["replay_blockers"])
    res.pop("_arrays", None)
    assert json.loads(json.dumps(res))["hardware_replay_ready"] is False
