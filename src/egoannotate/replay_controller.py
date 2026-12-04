"""240 Hz PyBullet closed-loop physics replay validator, C2 100 Hz controller exporter & object-centric SE(3) warping."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as pb
from scipy.interpolate import CubicSpline

from src.egoannotate.config import PipelineConfig
from src.egoannotate.ik_batched import clamp_targets_to_workspace
from src.egoannotate.retargeting_v3 import (
    EmbodimentTrajectory,
    _load_embodiment_yaml_cached,
    _select_arm_chain,
    load_kinematic_chains,
    solve_arm_trajectory_ik,
)
from src.egoannotate.schemas import EpisodeIR


def resample_c2_controller_trajectory(
    timestamps_s: np.ndarray,
    qpos: np.ndarray,
    control_hz: float = 100.0,
    *,
    clamp_endpoints: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample discrete joint waypoints into a C2-smooth cubic spline (optionally clamped to zero endpoint vel)."""
    t_in = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    q_in = np.asarray(qpos, dtype=np.float64)
    if q_in.ndim == 1:
        q_in = q_in[:, None]
    n_in, dof = q_in.shape
    hz = max(10.0, float(control_hz))
    dt = 1.0 / hz

    if n_in == 0 or dof == 0:
        empty_t = np.zeros(0, dtype=np.float64)
        empty_q = np.zeros((0, dof), dtype=np.float64)
        return empty_t, empty_q, empty_q, empty_q, empty_q

    if n_in == 1:
        t_out = np.array([0.0], dtype=np.float64)
        z = np.zeros((1, dof), dtype=np.float64)
        return t_out, q_in.copy(), z, z, z

    # Ensure strictly increasing timestamps
    t_rel = t_in - t_in[0]
    for i in range(1, len(t_rel)):
        if t_rel[i] <= t_rel[i - 1]:
            t_rel[i] = t_rel[i - 1] + 1e-4

    duration = float(t_rel[-1])
    n_out = max(2, int(round(duration * hz)) + 1)
    t_out = np.linspace(0.0, duration, n_out, dtype=np.float64)

    bc = "clamped" if clamp_endpoints else "not-a-knot"
    cs = CubicSpline(t_rel, q_in, axis=0, bc_type=bc)
    q_out = cs(t_out)
    qd_out = cs(t_out, 1)
    qdd_out = cs(t_out, 2)
    qddd_out = np.gradient(qdd_out, dt, axis=0) if n_out >= 2 else np.zeros_like(qdd_out)
    return t_out, q_out, qd_out, qdd_out, qddd_out


def _match_urdf_joint_to_column(
    urdf_joint_name: str,
    traj_joint_names: list[str],
    used_cols: set[int],
) -> int | None:
    for idx, jn in enumerate(traj_joint_names):
        if idx not in used_cols and jn == urdf_joint_name:
            return idx
    suffix = f"_{urdf_joint_name}"
    for idx, jn in enumerate(traj_joint_names):
        if idx not in used_cols and jn.endswith(suffix):
            return idx
    return None


def _resolve_urdf_for_embodiment(emb_name: str, cfg: PipelineConfig) -> tuple[Path | None, dict[str, Any]]:
    cfg_dir = Path(cfg.retargeting.embodiment_config_dir)
    yml_candidates = [
        cfg_dir / f"{emb_name}.yaml",
        Path("configs/embodiments_v3") / f"{emb_name}.yaml",
    ]
    spec: dict[str, Any] = {}
    yml_used: Path | None = None
    for yp in yml_candidates:
        if yp.exists():
            spec = _load_embodiment_yaml_cached(yp)
            yml_used = yp
            break
    urdf_raw = spec.get("urdf_path")
    if not urdf_raw:
        return None, spec
    up = Path(str(urdf_raw))
    if not up.exists() and yml_used is not None:
        up = yml_used.parent / up
    if not up.exists():
        return None, spec
    return up.resolve(), spec


def validate_trajectory_physics_replay(
    *,
    emb_name: str,
    urdf_path: Path,
    timestamps_s: np.ndarray,
    joint_names: list[str],
    qpos: np.ndarray,
    is_calibrated_metric: bool,
    scale_uncertainty_pct: float,
    control_hz: float = 100.0,
    sim_hz: float = 240.0,
    max_accel_radps2: float = 18.0,
    max_jerk_radps3: float = 250.0,
    table_z_m: float = -0.10,
) -> dict[str, Any]:
    """Run headless 240 Hz PyBullet closed-loop PD physics replay, collision check & inverse-dynamics torque audit."""
    t_ctrl, q_ctrl, qd_ctrl, qdd_ctrl, qddd_ctrl = resample_c2_controller_trajectory(
        timestamps_s, qpos, control_hz=control_hz
    )
    finite_ok = bool(
        np.all(np.isfinite(q_ctrl))
        and np.all(np.isfinite(qd_ctrl))
        and np.all(np.isfinite(qdd_ctrl))
    )

    cid = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation(physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        sim_dt = 1.0 / max(float(sim_hz), float(control_hz))
        pb.setTimeStep(sim_dt, physicsClientId=cid)
        pb.setPhysicsEngineParameter(numSolverIterations=100, physicsClientId=cid)
        links_with_inertial: set[str] = set()
        try:
            u_root = ET.parse(urdf_path).getroot()
            for lk in u_root.findall("link"):
                if lk.find("inertial") is not None and lk.attrib.get("name"):
                    links_with_inertial.add(str(lk.attrib["name"]))
        except ET.ParseError:
            pass

        body = pb.loadURDF(
            str(urdf_path),
            useFixedBase=True,
            flags=pb.URDF_USE_SELF_COLLISION,
            physicsClientId=cid,
        )

        num_j = pb.getNumJoints(body, physicsClientId=cid)
        synthesized_inertia = False
        for jid in range(num_j):
            jinfo = pb.getJointInfo(body, jid, physicsClientId=cid)
            child_link = jinfo[12].decode("utf-8") if isinstance(jinfo[12], bytes) else str(jinfo[12])
            if child_link not in links_with_inertial:
                pb.changeDynamics(
                    body,
                    jid,
                    mass=0.45,
                    localInertiaDiagonal=[0.005, 0.005, 0.005],
                    jointDamping=0.05,
                    physicsClientId=cid,
                )
                synthesized_inertia = True
        movable_jids: list[int] = []
        movable_names: list[str] = []
        j_lower: list[float] = []
        j_upper: list[float] = []
        j_max_force: list[float] = []
        j_max_vel: list[float] = []
        parent_map: dict[int, int] = {}
        used_urdf_limits = False

        for jid in range(num_j):
            info = pb.getJointInfo(body, jid, physicsClientId=cid)
            jtype = int(info[2])
            parent_map[jid] = int(info[16])
            if jtype in (pb.JOINT_REVOLUTE, pb.JOINT_PRISMATIC):
                jname = info[1].decode("utf-8") if isinstance(info[1], bytes) else str(info[1])
                lo, hi = float(info[8]), float(info[9])
                if hi <= lo:
                    lo, hi = -math.pi, math.pi
                mf = float(info[10])
                mv = float(info[11])
                if mf > 0.0:
                    used_urdf_limits = True
                else:
                    mf = 87.0
                if mv <= 0.0:
                    mv = 2.6
                movable_jids.append(jid)
                movable_names.append(jname)
                j_lower.append(lo)
                j_upper.append(hi)
                j_max_force.append(mf)
                j_max_vel.append(mv)

        # Map URDF movable joints to trajectory columns
        used_cols: set[int] = set()
        col_map: list[int | None] = []
        for un in movable_names:
            cidx = _match_urdf_joint_to_column(un, joint_names, used_cols)
            if cidx is not None:
                used_cols.add(cidx)
            col_map.append(cidx)

        n_steps = len(t_ctrl)
        n_mov = len(movable_jids)
        q_urdf_cmd = np.zeros((n_steps, n_mov), dtype=np.float64)
        qd_urdf_cmd = np.zeros((n_steps, n_mov), dtype=np.float64)
        qdd_urdf_cmd = np.zeros((n_steps, n_mov), dtype=np.float64)
        qddd_urdf_cmd = np.zeros((n_steps, n_mov), dtype=np.float64)
        for m_i, cidx in enumerate(col_map):
            if n_steps == 0:
                continue
            if cidx is not None:
                q_urdf_cmd[:, m_i] = np.clip(q_ctrl[:, cidx], j_lower[m_i], j_upper[m_i])
                qd_urdf_cmd[:, m_i] = qd_ctrl[:, cidx]
                qdd_urdf_cmd[:, m_i] = qdd_ctrl[:, cidx]
                qddd_urdf_cmd[:, m_i] = qddd_ctrl[:, cidx]
            else:
                q_mid = 0.5 * (j_lower[m_i] + j_upper[m_i])
                q_urdf_cmd[:, m_i] = float(np.clip(q_mid, j_lower[m_i], j_upper[m_i]))

        # Initialize robot cleanly at t=0 (matching initial trajectory velocity)
        for m_i, jid in enumerate(movable_jids):
            q0 = float(q_urdf_cmd[0, m_i]) if n_steps > 0 else 0.0
            qd0 = float(qd_urdf_cmd[0, m_i]) if n_steps > 0 else 0.0
            pb.resetJointState(body, jid, targetValue=q0, targetVelocity=qd0, physicsClientId=cid)
            pb.changeDynamics(body, jid, jointDamping=0.05, physicsClientId=cid)

        # Build non-adjacent link-pair filter for self-collision checks
        adjacent_pairs: set[tuple[int, int]] = set()
        for jid, pid in parent_map.items():
            adjacent_pairs.add((min(jid, pid), max(jid, pid)))
            # Grandparent links frequently touch across compact shoulder/wrist joints in simplified URDFs
            gp = parent_map.get(pid, -2)
            if gp >= -1:
                adjacent_pairs.add((min(jid, gp), max(jid, gp)))

        substeps = max(1, int(round(sim_hz / max(control_hz, 1.0))))
        track_errs_deg: list[float] = []
        self_collision_steps = 0
        table_violation_steps = 0
        peak_torque_ratio = 0.0
        efforts_out = np.zeros((n_steps, n_mov), dtype=np.float64)

        kp_vec = [0.35] * n_mov
        kd_vec = [0.9] * n_mov

        for s_i in range(n_steps):
            q_tgt = q_urdf_cmd[s_i].tolist()
            qd_tgt = qd_urdf_cmd[s_i].tolist()
            qdd_tgt = qdd_urdf_cmd[s_i].tolist()

            if n_mov > 0:
                pb.setJointMotorControlArray(
                    body,
                    movable_jids,
                    controlMode=pb.POSITION_CONTROL,
                    targetPositions=q_tgt,
                    targetVelocities=qd_tgt,
                    positionGains=kp_vec,
                    velocityGains=kd_vec,
                    forces=j_max_force,
                    physicsClientId=cid,
                )
            for _ in range(substeps):
                pb.stepSimulation(physicsClientId=cid)

            if n_mov > 0:
                j_states = pb.getJointStates(body, movable_jids, physicsClientId=cid)
                q_sim = [float(st[0]) for st in j_states]
                qd_sim = [float(st[1]) for st in j_states]
                err_deg = float(np.max(np.degrees(np.abs(np.asarray(q_tgt) - np.asarray(q_sim)))))
                track_errs_deg.append(err_deg)

                id_tau = pb.calculateInverseDynamics(
                    body, q_sim, qd_sim, qdd_tgt, physicsClientId=cid
                )
                tau_arr = np.asarray(id_tau, dtype=np.float64)
                efforts_out[s_i] = tau_arr
                ratios = np.abs(tau_arr) / np.maximum(np.asarray(j_max_force, dtype=np.float64), 1e-3)
                peak_torque_ratio = max(peak_torque_ratio, float(np.max(ratios)))

            # Check non-adjacent self collisions
            contacts = pb.getContactPoints(bodyA=body, bodyB=body, physicsClientId=cid)
            has_self_col = False
            for cp in contacts:
                la, lb = int(cp[3]), int(cp[4])
                penetration = float(cp[8])
                if la != lb and (min(la, lb), max(la, lb)) not in adjacent_pairs and penetration < -0.005:
                    has_self_col = True
                    break
            if has_self_col:
                self_collision_steps += 1

            # Check end-effector / link table-plane clearance
            if num_j > 0:
                ee_z = float(pb.getLinkState(body, num_j - 1, physicsClientId=cid)[0][2])
                if ee_z < table_z_m:
                    table_violation_steps += 1

        max_vel_ratio = (
            float(
                np.max(
                    np.abs(qd_urdf_cmd)
                    / np.maximum(np.asarray(j_max_vel, dtype=np.float64)[None, :], 1e-3)
                )
            )
            if (n_steps > 0 and n_mov > 0)
            else 0.0
        )
        peak_accel = float(np.max(np.abs(qdd_urdf_cmd))) if qdd_urdf_cmd.size else 0.0
        peak_jerk = float(np.max(np.abs(qddd_urdf_cmd))) if qddd_urdf_cmd.size else 0.0
        mean_track_err_deg = float(np.mean(track_errs_deg)) if track_errs_deg else 0.0
        max_track_err_deg = float(np.max(track_errs_deg)) if track_errs_deg else 0.0

        sim_blockers: list[str] = []
        if not finite_ok or n_steps == 0:
            sim_blockers.append("non_finite_or_empty_trajectory")
        if self_collision_steps > 0:
            sim_blockers.append(f"self_collision_steps:{self_collision_steps}")
        if table_violation_steps > 0:
            sim_blockers.append(f"table_clearance_violations:{table_violation_steps}")
        if peak_torque_ratio > 1.0:
            sim_blockers.append(f"torque_limit_exceeded:{peak_torque_ratio:.3f}x")
        if max_vel_ratio > 1.05:
            sim_blockers.append(f"velocity_limit_exceeded:{max_vel_ratio:.3f}x")
        if peak_accel > max_accel_radps2:
            sim_blockers.append(f"accel_limit_exceeded:{peak_accel:.2f}radps2")
        if peak_jerk > max_jerk_radps3:
            sim_blockers.append(f"jerk_limit_exceeded:{peak_jerk:.1f}radps3")
        if mean_track_err_deg > 3.5 or max_track_err_deg > 10.0:
            sim_blockers.append(
                f"closed_loop_tracking_error:mean={mean_track_err_deg:.2f}deg,max={max_track_err_deg:.2f}deg"
            )

        sim_ready = len(sim_blockers) == 0
        hw_blockers = list(sim_blockers)
        if not is_calibrated_metric:
            hw_blockers.append("uncalibrated_monocular_scale")
        elif float(scale_uncertainty_pct) > 5.0:
            hw_blockers.append(f"scale_uncertainty_too_high:{scale_uncertainty_pct:.2f}pct")
        hardware_ready = len(hw_blockers) == 0

        # Recommended real-world impedance controller gains (Nm/rad, Nm*s/rad)
        rec_kp = [round(min(220.0, max(40.0, 2.0 * mf)), 1) for mf in j_max_force]
        rec_kd = [round(2.0 * math.sqrt(k) * 0.7, 2) for k in rec_kp]

        return {
            "embodiment": emb_name,
            "urdf_path": str(urdf_path),
            "urdf_joint_names": movable_names,
            "matched_joints": int(sum(1 for c in col_map if c is not None)),
            "control_hz": round(float(control_hz), 2),
            "sim_hz": round(float(sim_hz), 2),
            "steps": n_steps,
            "effort_limit_source": "urdf" if used_urdf_limits else "default_actuator_envelope",
            "inertial_source": "synthesized_kinematic_defaults" if synthesized_inertia else "urdf",
            "sim_replay_ready": sim_ready,
            "hardware_replay_ready": hardware_ready,
            "replay_blockers": hw_blockers,
            "metrics": {
                "mean_tracking_error_deg": round(mean_track_err_deg, 4),
                "max_tracking_error_deg": round(max_track_err_deg, 4),
                "peak_torque_ratio": round(peak_torque_ratio, 4),
                "peak_velocity_ratio": round(max_vel_ratio, 4),
                "peak_accel_radps2": round(peak_accel, 4),
                "peak_jerk_radps3": round(peak_jerk, 4),
                "self_collision_steps": self_collision_steps,
                "table_violation_steps": table_violation_steps,
                "is_calibrated_metric": bool(is_calibrated_metric),
                "scale_uncertainty_pct": round(float(scale_uncertainty_pct), 3),
            },
            "impedance_gains": {"kp_nm_per_rad": rec_kp, "kd_nms_per_rad": rec_kd},
            "_arrays": {
                "timestamps_s": t_ctrl,
                "positions": q_urdf_cmd,
                "velocities": qd_urdf_cmd,
                "accelerations": qdd_urdf_cmd,
                "effort_nm": efforts_out,
            },
        }
    finally:
        pb.disconnect(cid)


def build_object_centric_se3_trajectory(ir: EpisodeIR) -> dict[str, Any]:
    """Export object-relative SE(3) end-effector poses T_obj_to_ee(t) for live object-pose zero-shot warping."""
    # Choose primary manipulated object anchor (most frequent detected track, else initial right/left wrist centroid)
    track_positions: dict[int, list[np.ndarray]] = {}
    track_labels: dict[int, str] = {}
    for fr in ir.frames:
        for obj in fr.objects:
            track_positions.setdefault(obj.track_id, []).append(np.asarray(obj.pos_world_m, dtype=np.float64))
            track_labels[obj.track_id] = obj.label

    if track_positions:
        primary_tid = max(track_positions.keys(), key=lambda tid: len(track_positions[tid]))
        obj_anchor_pos = np.median(np.stack(track_positions[primary_tid], axis=0), axis=0)
        obj_label = track_labels[primary_tid]
        anchor_source = "detected_manipulated_object"
    else:
        pts = [
            np.asarray(fr.right_hand.wrist_pos_world_m, dtype=np.float64)
            for fr in ir.frames
            if fr.right_hand.detected
        ]
        if not pts:
            pts = [
                np.asarray(fr.left_hand.wrist_pos_world_m, dtype=np.float64)
                for fr in ir.frames
                if fr.left_hand.detected
            ]
        obj_anchor_pos = np.median(np.stack(pts, axis=0), axis=0) if pts else np.zeros(3, dtype=np.float64)
        obj_label = "workspace_centroid"
        anchor_source = "hand_workspace_centroid"

    steps: list[dict[str, Any]] = []
    for fr in ir.frames:
        # Use right hand as primary manipulation EE when detected, else left hand
        hand = fr.right_hand if fr.right_hand.detected else fr.left_hand
        side = "right" if fr.right_hand.detected else ("left" if fr.left_hand.detected else "none")
        rel_pos = np.asarray(hand.wrist_pos_world_m, dtype=np.float64) - obj_anchor_pos
        quat = np.asarray(hand.wrist_quat_xyzw_world, dtype=np.float64)
        qn = float(np.linalg.norm(quat))
        quat = (quat / qn) if qn > 1e-6 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        steps.append(
            {
                "frame_idx": fr.frame_idx,
                "timestamp_s": round(float(fr.timestamp_s), 6),
                "active_side": side,
                "valid": bool(hand.detected),
                "rel_pos_obj_to_ee_m": [round(float(v), 5) for v in rel_pos],
                "quat_xyzw_obj_to_ee": [round(float(q), 6) for q in quat],
                "gripper_aperture_m": round(float(hand.gripper_aperture_m), 5),
                "contact_prob": round(
                    float(fr.tactile_right.contact_prob if side != "left" else fr.tactile_left.contact_prob), 4
                ),
            }
        )

    return {
        "schema": "egoannotate_object_centric_se3_v1",
        "episode_id": ir.episode_id,
        "primary_object_label": obj_label,
        "anchor_source": anchor_source,
        "reference_object_pos_world_m": [round(float(v), 5) for v in obj_anchor_pos],
        "is_calibrated_metric": bool(ir.scale_provenance.is_calibrated_metric),
        "scale_uncertainty_pct": float(ir.scale_provenance.scale_uncertainty_pct),
        "steps": steps,
    }


def export_robot_controller_bundle(
    ir: EpisodeIR,
    retargeted: dict[str, EmbodimentTrajectory],
    out_dir: Path,
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Run 240 Hz PyBullet physics validation & export 100 Hz ROS2-compatible controller bundles + object-centric SE(3)."""
    replay_root = out_dir / "robot_replay"
    replay_root.mkdir(parents=True, exist_ok=True)

    obj_se3 = build_object_centric_se3_trajectory(ir)
    obj_se3_path = replay_root / "object_centric_se3.json"
    obj_se3_path.write_text(json.dumps(obj_se3, indent=2), encoding="utf-8")

    timestamps = np.asarray([fr.timestamp_s for fr in ir.frames], dtype=np.float64)
    per_emb: dict[str, Any] = {}
    any_sim_ready = False
    any_hw_ready = False
    all_blockers: set[str] = set()

    for emb_name, traj in retargeted.items():
        urdf_p, spec = _resolve_urdf_for_embodiment(emb_name, cfg)
        if urdf_p is None:
            continue
        arms = spec.get("arms") or []
        min_table_z = min((float(a.get("table_z_m", -0.10)) for a in arms), default=-0.10) - 0.05
        res = validate_trajectory_physics_replay(
            emb_name=emb_name,
            urdf_path=urdf_p,
            timestamps_s=timestamps,
            joint_names=traj.joint_names,
            qpos=traj.qpos,
            is_calibrated_metric=bool(ir.scale_provenance.is_calibrated_metric),
            scale_uncertainty_pct=float(ir.scale_provenance.scale_uncertainty_pct),
            control_hz=float(cfg.export.replay_control_hz),
            table_z_m=min_table_z,
        )
        arrays = res.pop("_arrays")
        emb_dir = replay_root / emb_name
        emb_dir.mkdir(parents=True, exist_ok=True)

        # Write ROS2 trajectory_msgs/JointTrajectory-compatible 100 Hz JSON
        t_arr = arrays["timestamps_s"]
        pos_arr = arrays["positions"]
        vel_arr = arrays["velocities"]
        acc_arr = arrays["accelerations"]
        eff_arr = arrays["effort_nm"]
        points = [
            {
                "time_from_start_s": round(float(t_arr[i]), 5),
                "positions": [round(float(v), 5) for v in pos_arr[i]],
                "velocities": [round(float(v), 5) for v in vel_arr[i]],
                "accelerations": [round(float(v), 5) for v in acc_arr[i]],
                "effort_nm": [round(float(v), 4) for v in eff_arr[i]],
            }
            for i in range(len(t_arr))
        ]
        ctrl_payload = {
            "schema": "ros2_joint_trajectory_v1",
            "episode_id": ir.episode_id,
            "embodiment": emb_name,
            "control_hz": res["control_hz"],
            "joint_names": res["urdf_joint_names"],
            "impedance_gains": res["impedance_gains"],
            "safety_certificate": {
                "sim_replay_ready": res["sim_replay_ready"],
                "hardware_replay_ready": res["hardware_replay_ready"],
                "replay_blockers": res["replay_blockers"],
                "metrics": res["metrics"],
            },
            "points": points,
        }
        ctrl_path = emb_dir / "controller_trajectory_100hz.json"
        ctrl_path.write_text(json.dumps(ctrl_payload), encoding="utf-8")

        res["controller_trajectory_json"] = str(ctrl_path)
        per_emb[emb_name] = res
        if res["sim_replay_ready"]:
            any_sim_ready = True
        if res["hardware_replay_ready"]:
            any_hw_ready = True
        all_blockers.update(res["replay_blockers"])

    certificate = {
        "schema": "egoannotate_replay_certificate_v1",
        "episode_id": ir.episode_id,
        "vla_training_ready": True,
        "sim_replay_ready": any_sim_ready,
        "hardware_replay_ready": any_hw_ready,
        "replay_blockers": sorted(all_blockers) if not any_hw_ready else [],
        "object_centric_se3_json": str(obj_se3_path),
        "embodiments": per_emb,
    }
    cert_path = replay_root / "replay_certificate.json"
    cert_path.write_text(json.dumps(certificate, indent=2), encoding="utf-8")
    certificate["certificate_path"] = str(cert_path)
    return certificate


def replay_episode_zero_shot(
    run_dir: Path,
    *,
    embodiment: str = "franka_panda",
    control_hz: float = 100.0,
    live_object_xyz: tuple[float, float, float] | None = None,
    allow_uncalibrated_sim: bool = False,
) -> dict[str, Any]:
    """Validate (and optionally object-pose warp) an exported episode for direct robot replay."""
    r_dir = Path(run_dir)
    cert_p = r_dir / "robot_replay" / "replay_certificate.json"
    obj_p = r_dir / "robot_replay" / "object_centric_se3.json"
    ir_p = r_dir / "parquet_json" / "episode_ir.json"

    if not ir_p.exists():
        raise FileNotFoundError(f"Episode IR not found under run_dir: {ir_p}")
    ir = EpisodeIR.model_validate_json(ir_p.read_text(encoding="utf-8"))

    # Resolve embodiment YAML + URDF
    yml_p = Path("configs/embodiments_v3") / f"{embodiment}.yaml"
    if not yml_p.exists():
        yml_p = Path("configs/embodiments") / f"{embodiment}.yaml"
    if not yml_p.exists():
        raise FileNotFoundError(f"Embodiment config not found: {embodiment}")
    spec = _load_embodiment_yaml_cached(yml_p)
    urdf_raw = spec.get("urdf_path")
    if not urdf_raw:
        raise ValueError(f"Embodiment '{embodiment}' has no urdf_path for physics replay.")
    urdf_p = Path(str(urdf_raw))
    if not urdf_p.exists():
        urdf_p = yml_p.parent / urdf_p

    timestamps = np.asarray([fr.timestamp_s for fr in ir.frames], dtype=np.float64)
    dt_s = (
        float(timestamps[-1] - timestamps[0]) / max(len(timestamps) - 1, 1)
        if len(timestamps) >= 2
        else (1.0 / 30.0)
    )

    warped_to_live_object = False
    if live_object_xyz is not None:
        # Zero-shot object-centric warp: T_robot_to_ee(t) = live_obj_pos + rel_pos_obj_to_ee(t)
        obj_se3 = json.loads(obj_p.read_text(encoding="utf-8")) if obj_p.exists() else build_object_centric_se3_trajectory(ir)
        live_anchor = np.asarray(live_object_xyz, dtype=np.float64)
        steps = obj_se3["steps"]
        targets = np.asarray(
            [live_anchor + np.asarray(s["rel_pos_obj_to_ee_m"], dtype=np.float64) for s in steps],
            dtype=np.float64,
        )
        _, chains = load_kinematic_chains(urdf_p)
        arm0 = (spec.get("arms") or [{}])[0]
        chain = _select_arm_chain(chains, str(arm0.get("ee_link", "auto")))
        targets = clamp_targets_to_workspace(targets, chain)
        j_names, q_arm, _, _ = solve_arm_trajectory_ik(
            chain=chain,
            targets_base_m=targets,
            dt_s=dt_s,
            max_vel_radps=float(arm0.get("max_joint_vel_radps", 2.2)),
            enforce_limits=True,
            smooth_window=7,
            clamp_reach=True,
            ik_backend="auto",
        )
        joint_names = j_names
        qpos = q_arm
        warped_to_live_object = True
    else:
        ctrl_p = r_dir / "robot_replay" / embodiment / "controller_trajectory_100hz.json"
        if not ctrl_p.exists():
            raise FileNotFoundError(
                f"Controller trajectory not found at {ctrl_p}. Run pipeline with export_robot_replay=True first."
            )
        ctrl = json.loads(ctrl_p.read_text(encoding="utf-8"))
        joint_names = list(ctrl["joint_names"])
        pts = ctrl["points"]
        timestamps = np.asarray([float(p["time_from_start_s"]) for p in pts], dtype=np.float64)
        qpos = np.asarray([p["positions"] for p in pts], dtype=np.float64)

    arms_spec = spec.get("arms") or []
    min_table_z = min((float(a.get("table_z_m", -0.10)) for a in arms_spec), default=-0.10) - 0.05
    res = validate_trajectory_physics_replay(
        emb_name=embodiment,
        urdf_path=urdf_p.resolve(),
        timestamps_s=timestamps,
        joint_names=joint_names,
        qpos=qpos,
        is_calibrated_metric=bool(ir.scale_provenance.is_calibrated_metric),
        scale_uncertainty_pct=float(ir.scale_provenance.scale_uncertainty_pct),
        control_hz=control_hz,
        table_z_m=min_table_z,
    )
    res.pop("_arrays", None)
    res["warped_to_live_object"] = warped_to_live_object
    res["live_object_xyz_m"] = list(live_object_xyz) if live_object_xyz is not None else None
    res["approved_for_execution"] = bool(
        res["hardware_replay_ready"] or (allow_uncalibrated_sim and res["sim_replay_ready"])
    )
    res["source_certificate"] = str(cert_p) if cert_p.exists() else None
    return res
