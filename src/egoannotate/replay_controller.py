"""Exact-clock PyBullet closed-loop physics replay validator, C2 100 Hz binary controller export & 6-DoF SE(3) warp."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pybullet as pb
from scipy.interpolate import CubicSpline
from scipy.signal import butter, savgol_filter, sosfiltfilt
from scipy.spatial.transform import Rotation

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


def condition_joint_trajectory(
    qpos: np.ndarray,
    timestamps_s: np.ndarray | None = None,
    *,
    cutoff_hz: float = 2.2,
    window_length: int = 7,
    polyorder: int = 3,
) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth low-pass conditioning to damp perception jitter without masking teleports."""
    q_in = np.asarray(qpos, dtype=np.float64)
    if q_in.ndim == 1:
        q_in = q_in[:, None]
    n_in = q_in.shape[0]
    if n_in < 5:
        return q_in.copy()

    sample_hz = 30.0
    if timestamps_s is not None and len(timestamps_s) >= 2:
        diffs = np.diff(np.asarray(timestamps_s, dtype=np.float64).reshape(-1))
        pos_diffs = diffs[diffs > 1e-6]
        if pos_diffs.size > 0:
            sample_hz = float(1.0 / np.median(pos_diffs))

    if n_in >= 12 and sample_hz > (2.2 * cutoff_hz):
        sos = butter(4, cutoff_hz / (0.5 * sample_hz), btype="low", output="sos")
        padlen = min(15, n_in - 1)
        return np.asarray(sosfiltfilt(sos, q_in, axis=0, padlen=padlen), dtype=np.float64)

    w = min(int(window_length), n_in if n_in % 2 == 1 else n_in - 1)
    if w < 5 or w <= polyorder:
        return q_in.copy()
    return np.asarray(savgol_filter(q_in, window_length=w, polyorder=polyorder, axis=0), dtype=np.float64)


def resample_c2_controller_trajectory(
    timestamps_s: np.ndarray,
    qpos: np.ndarray,
    control_hz: float = 100.0,
    *,
    clamp_endpoints: bool = False,
    condition_jitter: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample discrete joint waypoints into a C2-smooth cubic spline."""
    t_in = np.asarray(timestamps_s, dtype=np.float64).reshape(-1)
    q_in = np.asarray(qpos, dtype=np.float64)
    if q_in.ndim == 1:
        q_in = q_in[:, None]
    if condition_jitter:
        q_in = condition_joint_trajectory(q_in, timestamps_s=t_in)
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
    *,
    preferred_prefix: str | None = None,
) -> int | None:
    if preferred_prefix:
        pref_name = f"{preferred_prefix}_{urdf_joint_name}"
        for idx, jn in enumerate(traj_joint_names):
            if idx not in used_cols and jn == pref_name:
                return idx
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


def _needs_split_arm_validation(
    spec: dict[str, Any],
    urdf_path: Path,
    joint_names: list[str],
) -> list[str]:
    """Return arm side prefixes when a bimanual YAML shares a single-arm URDF (e.g., dual_arm_franka)."""
    arms = spec.get("arms") or []
    sides = [str(a["side"]) for a in arms if a.get("side")]
    if len(sides) < 2:
        return []
    cid = pb.connect(pb.DIRECT)
    try:
        body = pb.loadURDF(str(urdf_path), useFixedBase=True, physicsClientId=cid)
        urdf_mov = [
            (pb.getJointInfo(body, j, physicsClientId=cid)[1].decode("utf-8"))
            for j in range(pb.getNumJoints(body, physicsClientId=cid))
            if pb.getJointInfo(body, j, physicsClientId=cid)[2] in (pb.JOINT_REVOLUTE, pb.JOINT_PRISMATIC)
        ]
    finally:
        pb.disconnect(cid)
    if not urdf_mov:
        return []
    # If URDF already encodes both sides (e.g., left_shoulder_pitch + right_shoulder_pitch), run once as native bimanual.
    has_side_in_urdf = all(any(un.startswith(f"{s}_") for un in urdf_mov) for s in sides)
    if has_side_in_urdf:
        return []
    # Check if trajectory exposes prefixed columns for each arm side matching the shared single-arm URDF.
    matched_sides = [s for s in sides if any(f"{s}_{urdf_mov[0]}" == jn for jn in joint_names)]
    return matched_sides if len(matched_sides) >= 2 else []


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
    condition_jitter: bool = True,
    arm_prefix: str | None = None,
) -> dict[str, Any]:
    """Run exact-clock headless PyBullet closed-loop PD physics replay, multi-TCP clearance & torque audit."""
    _, raw_q_ctrl, _, _, raw_qddd = resample_c2_controller_trajectory(
        timestamps_s, qpos, control_hz=control_hz, condition_jitter=False
    )
    raw_peak_jerk = float(np.max(np.abs(raw_qddd))) if raw_qddd.size else 0.0

    t_ctrl, q_ctrl, qd_ctrl, qdd_ctrl, qddd_ctrl = resample_c2_controller_trajectory(
        timestamps_s, qpos, control_hz=control_hz, condition_jitter=condition_jitter
    )
    max_cond_dev_deg = (
        float(np.max(np.degrees(np.abs(q_ctrl - raw_q_ctrl))))
        if (q_ctrl.size and raw_q_ctrl.shape == q_ctrl.shape)
        else 0.0
    )
    finite_ok = bool(
        np.all(np.isfinite(q_ctrl))
        and np.all(np.isfinite(qd_ctrl))
        and np.all(np.isfinite(qdd_ctrl))
    )

    # Area #2: exact integer substep ratio so substeps * sim_dt == 1.0 / control_hz (zero time dilation)
    ctrl_hz_eff = max(10.0, float(control_hz))
    substeps = max(1, math.ceil(float(sim_hz) / ctrl_hz_eff))
    effective_sim_hz = ctrl_hz_eff * float(substeps)
    sim_dt = 1.0 / effective_sim_hz

    cid = pb.connect(pb.DIRECT)
    try:
        pb.resetSimulation(physicsClientId=cid)
        pb.setGravity(0.0, 0.0, -9.81, physicsClientId=cid)
        pb.setTimeStep(sim_dt, physicsClientId=cid)
        pb.setPhysicsEngineParameter(numSolverIterations=25, physicsClientId=cid)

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
            flags=(
                pb.URDF_USE_SELF_COLLISION
                | pb.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
                | pb.URDF_USE_INERTIA_FROM_FILE
            ),
            physicsClientId=cid,
        )

        num_j = pb.getNumJoints(body, physicsClientId=cid)
        synthesized_inertia = False
        movable_jids: list[int] = []
        movable_names: list[str] = []
        j_lower: list[float] = []
        j_upper: list[float] = []
        j_max_force: list[float] = []
        j_max_vel: list[float] = []
        parent_map: dict[int, int] = {}
        link_names: dict[int, str] = {}
        used_urdf_limits = False

        for jid in range(num_j):
            info = pb.getJointInfo(body, jid, physicsClientId=cid)
            jtype = int(info[2])
            parent_map[jid] = int(info[16])
            child_link = info[12].decode("utf-8") if isinstance(info[12], bytes) else str(info[12])
            link_names[jid] = child_link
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
            else:
                dyn_info = pb.getDynamicsInfo(body, jid, physicsClientId=cid)
                diag = [float(v) for v in dyn_info[2]]
                if any(v < 1e-5 for v in diag):
                    pb.changeDynamics(
                        body,
                        jid,
                        localInertiaDiagonal=[max(v, 0.001) for v in diag],
                        physicsClientId=cid,
                    )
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

        # Area #3a: collect ALL leaf / TCP end-effector links (catches both left_hand_tcp and right_hand_tcp)
        parent_ids = set(parent_map.values())
        tcp_link_ids: list[int] = sorted(
            {
                jid
                for jid in range(num_j)
                if (jid not in parent_ids)
                or any(tok in link_names[jid].lower() for tok in ("tcp", "hand", "_ee", "tip"))
            }
        )
        if not tcp_link_ids and num_j > 0:
            tcp_link_ids = [num_j - 1]
        checked_tcp_names = [link_names[lid] for lid in tcp_link_ids]

        used_cols: set[int] = set()
        col_map: list[int | None] = []
        for un in movable_names:
            cidx = _match_urdf_joint_to_column(
                un, joint_names, used_cols, preferred_prefix=arm_prefix
            )
            if cidx is not None:
                used_cols.add(cidx)
            col_map.append(cidx)

        if condition_jitter and len(timestamps_s) >= 15 and qpos.shape[0] >= 15 and len(movable_jids) > 0:
            j_vel_arr_pre = np.maximum(np.asarray(j_max_vel, dtype=np.float64), 1e-3)
            matched_pairs = [(m_i, cidx) for m_i, cidx in enumerate(col_map) if cidx is not None]
            if matched_pairs:
                for cand_hz in (1.8, 1.4, 1.1, 0.85):
                    cur_vr = max(
                        float(np.max(np.abs(qd_ctrl[:, cidx]) / j_vel_arr_pre[m_i]))
                        for m_i, cidx in matched_pairs
                    )
                    cur_acc = max(float(np.max(np.abs(qdd_ctrl[:, cidx]))) for _, cidx in matched_pairs)
                    cur_jrk = max(float(np.max(np.abs(qddd_ctrl[:, cidx]))) for _, cidx in matched_pairs)
                    if cur_vr <= 0.98 and cur_acc <= 0.95 * max_accel_radps2 and cur_jrk <= 0.95 * max_jerk_radps3:
                        break
                    q_cand_in = condition_joint_trajectory(qpos, timestamps_s=timestamps_s, cutoff_hz=cand_hz)
                    t_c, q_c, qd_c, qdd_c, qddd_c = resample_c2_controller_trajectory(
                        timestamps_s, q_cand_in, control_hz=control_hz, condition_jitter=False
                    )
                    cand_dev = (
                        float(np.max(np.degrees(np.abs(q_c - raw_q_ctrl))))
                        if (q_c.size and raw_q_ctrl.shape == q_c.shape)
                        else 0.0
                    )
                    if cand_dev > 20.0:
                        break
                    t_ctrl, q_ctrl, qd_ctrl, qdd_ctrl, qddd_ctrl = t_c, q_c, qd_c, qdd_c, qddd_c
                    max_cond_dev_deg = cand_dev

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

        for m_i, jid in enumerate(movable_jids):
            q0 = float(q_urdf_cmd[0, m_i]) if n_steps > 0 else 0.0
            qd0 = float(qd_urdf_cmd[0, m_i]) if n_steps > 0 else 0.0
            pb.resetJointState(body, jid, targetValue=q0, targetVelocity=qd0, physicsClientId=cid)
            pb.changeDynamics(body, jid, jointDamping=0.05, physicsClientId=cid)

        adjacent_pairs: set[tuple[int, int]] = set()
        for jid, pid in parent_map.items():
            adjacent_pairs.add((min(jid, pid), max(jid, pid)))
            gp = parent_map.get(pid, -2)
            if gp >= -1:
                adjacent_pairs.add((min(jid, gp), max(jid, gp)))
        for la, lb in adjacent_pairs:
            if la >= -1 and lb >= -1 and la != lb:
                pb.setCollisionFilterPair(body, body, la, lb, enableCollision=0, physicsClientId=cid)

        track_errs_deg: list[float] = []
        self_collision_steps = 0
        table_violation_steps = 0
        peak_torque_ratio = 0.0
        efforts_out = np.zeros((n_steps, n_mov), dtype=np.float64)

        kp_vec = [0.35] * n_mov
        kd_vec = [0.9] * n_mov
        max_force_arr = np.maximum(np.asarray(j_max_force, dtype=np.float64), 1e-3)
        q_cmd_rows = q_urdf_cmd.tolist()
        qd_cmd_rows = qd_urdf_cmd.tolist()
        qdd_cmd_rows = qdd_urdf_cmd.tolist()
        check_stride = 1 if n_steps <= 600 else max(1, round(ctrl_hz_eff / 33.3))

        for s_i in range(n_steps):
            q_tgt = q_cmd_rows[s_i]
            qd_tgt = qd_cmd_rows[s_i]
            qdd_tgt = qdd_cmd_rows[s_i]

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
                ratios = np.abs(tau_arr) / max_force_arr
                peak_torque_ratio = max(peak_torque_ratio, float(np.max(ratios)))

            if (s_i % check_stride) == 0 or s_i == n_steps - 1:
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

                if tcp_link_ids:
                    link_states = pb.getLinkStates(body, tcp_link_ids, physicsClientId=cid)
                    if any(float(ls[0][2]) < table_z_m for ls in link_states):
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
        if max_cond_dev_deg > 25.0:
            sim_blockers.append(f"conditioning_deviation_exceeded:{max_cond_dev_deg:.1f}deg")

        sim_ready = len(sim_blockers) == 0
        hw_blockers = list(sim_blockers)
        if not is_calibrated_metric:
            hw_blockers.append("uncalibrated_monocular_scale")
        elif float(scale_uncertainty_pct) > 5.0:
            hw_blockers.append(f"scale_uncertainty_too_high:{scale_uncertainty_pct:.2f}pct")
        hardware_ready = len(hw_blockers) == 0

        rec_kp = [round(min(220.0, max(40.0, 2.0 * mf)), 1) for mf in j_max_force]
        rec_kd = [round(2.0 * math.sqrt(k) * 0.7, 2) for k in rec_kp]
        out_joint_names = (
            [f"{arm_prefix}_{un}" for un in movable_names] if arm_prefix else movable_names
        )

        return {
            "embodiment": emb_name,
            "urdf_path": str(urdf_path),
            "urdf_joint_names": out_joint_names,
            "matched_joints": int(sum(1 for c in col_map if c is not None)),
            "matched_source_cols": sorted(int(c) for c in col_map if c is not None),
            "validated_arms": [arm_prefix] if arm_prefix else ["all"],
            "checked_tcp_links": checked_tcp_names,
            "control_hz": round(ctrl_hz_eff, 2),
            "sim_hz": round(effective_sim_hz, 2),
            "substeps_per_control_tick": substeps,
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
                "raw_peak_jerk_radps3": round(raw_peak_jerk, 4),
                "max_conditioning_deviation_deg": round(max_cond_dev_deg, 4),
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


def _validate_embodiment_with_dual_arm_support(
    *,
    emb_name: str,
    spec: dict[str, Any],
    urdf_path: Path,
    timestamps_s: np.ndarray,
    joint_names: list[str],
    qpos: np.ndarray,
    is_calibrated_metric: bool,
    scale_uncertainty_pct: float,
    control_hz: float,
    table_z_m: float,
) -> dict[str, Any]:
    """Validate single-arm, native bimanual, OR shared-URDF dual-arm embodiments (Area #3b)."""
    split_sides = _needs_split_arm_validation(spec, urdf_path, joint_names)
    if not split_sides:
        return validate_trajectory_physics_replay(
            emb_name=emb_name,
            urdf_path=urdf_path,
            timestamps_s=timestamps_s,
            joint_names=joint_names,
            qpos=qpos,
            is_calibrated_metric=is_calibrated_metric,
            scale_uncertainty_pct=scale_uncertainty_pct,
            control_hz=control_hz,
            table_z_m=table_z_m,
        )

    per_side: list[dict[str, Any]] = []
    for side in split_sides:
        per_side.append(
            validate_trajectory_physics_replay(
                emb_name=emb_name,
                urdf_path=urdf_path,
                timestamps_s=timestamps_s,
                joint_names=joint_names,
                qpos=qpos,
                is_calibrated_metric=is_calibrated_metric,
                scale_uncertainty_pct=scale_uncertainty_pct,
                control_hz=control_hz,
                table_z_m=table_z_m,
                arm_prefix=side,
            )
        )

    base = dict(per_side[0])
    all_jnames: list[str] = []
    all_kp: list[float] = []
    all_kd: list[float] = []
    all_tcps: list[str] = []
    all_blockers: set[str] = set()
    for sr, side in zip(per_side, split_sides, strict=True):
        all_jnames.extend(sr["urdf_joint_names"])
        all_kp.extend(sr["impedance_gains"]["kp_nm_per_rad"])
        all_kd.extend(sr["impedance_gains"]["kd_nms_per_rad"])
        all_tcps.extend([f"{side}_{t}" for t in sr["checked_tcp_links"]])
        all_blockers.update(sr["replay_blockers"])

    base["urdf_joint_names"] = all_jnames
    base["matched_joints"] = int(sum(int(sr["matched_joints"]) for sr in per_side))
    base["matched_source_cols"] = sorted(
        {int(c) for sr in per_side for c in sr.get("matched_source_cols", [])}
    )
    base["validated_arms"] = list(split_sides)
    base["checked_tcp_links"] = all_tcps
    base["sim_replay_ready"] = all(bool(sr["sim_replay_ready"]) for sr in per_side)
    base["hardware_replay_ready"] = all(bool(sr["hardware_replay_ready"]) for sr in per_side)
    base["replay_blockers"] = sorted(all_blockers)
    base["impedance_gains"] = {"kp_nm_per_rad": all_kp, "kd_nms_per_rad": all_kd}
    base["metrics"] = {
        "mean_tracking_error_deg": round(max(float(sr["metrics"]["mean_tracking_error_deg"]) for sr in per_side), 4),
        "max_tracking_error_deg": round(max(float(sr["metrics"]["max_tracking_error_deg"]) for sr in per_side), 4),
        "peak_torque_ratio": round(max(float(sr["metrics"]["peak_torque_ratio"]) for sr in per_side), 4),
        "peak_velocity_ratio": round(max(float(sr["metrics"]["peak_velocity_ratio"]) for sr in per_side), 4),
        "peak_accel_radps2": round(max(float(sr["metrics"]["peak_accel_radps2"]) for sr in per_side), 4),
        "peak_jerk_radps3": round(max(float(sr["metrics"]["peak_jerk_radps3"]) for sr in per_side), 4),
        "raw_peak_jerk_radps3": round(max(float(sr["metrics"]["raw_peak_jerk_radps3"]) for sr in per_side), 4),
        "max_conditioning_deviation_deg": round(
            max(float(sr["metrics"]["max_conditioning_deviation_deg"]) for sr in per_side), 4
        ),
        "self_collision_steps": int(sum(int(sr["metrics"]["self_collision_steps"]) for sr in per_side)),
        "table_violation_steps": int(sum(int(sr["metrics"]["table_violation_steps"]) for sr in per_side)),
        "is_calibrated_metric": bool(is_calibrated_metric),
        "scale_uncertainty_pct": round(float(scale_uncertainty_pct), 3),
    }
    base["_arrays"] = {
        "timestamps_s": per_side[0]["_arrays"]["timestamps_s"],
        "positions": np.concatenate([sr["_arrays"]["positions"] for sr in per_side], axis=1),
        "velocities": np.concatenate([sr["_arrays"]["velocities"] for sr in per_side], axis=1),
        "accelerations": np.concatenate([sr["_arrays"]["accelerations"] for sr in per_side], axis=1),
        "effort_nm": np.concatenate([sr["_arrays"]["effort_nm"] for sr in per_side], axis=1),
    }
    return base


def build_object_centric_se3_trajectory(ir: EpisodeIR) -> dict[str, Any]:
    """Export bimanual object-relative SE(3) end-effector poses T_obj_to_ee(t) for 6-DoF live warping."""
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

    def _norm_quat(raw_q: list[float]) -> list[float]:
        q = np.asarray(raw_q, dtype=np.float64)
        qn = float(np.linalg.norm(q))
        q = (q / qn) if qn > 1e-6 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        return [round(float(v), 6) for v in q]

    steps: list[dict[str, Any]] = []
    for fr in ir.frames:
        hand = fr.right_hand if fr.right_hand.detected else fr.left_hand
        side = "right" if fr.right_hand.detected else ("left" if fr.left_hand.detected else "none")
        rel_primary = np.asarray(hand.wrist_pos_world_m, dtype=np.float64) - obj_anchor_pos
        rel_left = np.asarray(fr.left_hand.wrist_pos_world_m, dtype=np.float64) - obj_anchor_pos
        rel_right = np.asarray(fr.right_hand.wrist_pos_world_m, dtype=np.float64) - obj_anchor_pos
        steps.append(
            {
                "frame_idx": fr.frame_idx,
                "timestamp_s": round(float(fr.timestamp_s), 6),
                "active_side": side,
                "valid": bool(hand.detected),
                "rel_pos_obj_to_ee_m": [round(float(v), 5) for v in rel_primary],
                "quat_xyzw_obj_to_ee": _norm_quat(hand.wrist_quat_xyzw_world),
                "gripper_aperture_m": round(float(hand.gripper_aperture_m), 5),
                "contact_prob": round(
                    float(fr.tactile_right.contact_prob if side != "left" else fr.tactile_left.contact_prob), 4
                ),
                "left_valid": bool(fr.left_hand.detected),
                "left_rel_pos_obj_to_ee_m": [round(float(v), 5) for v in rel_left],
                "left_quat_xyzw_obj_to_ee": _norm_quat(fr.left_hand.wrist_quat_xyzw_world),
                "left_gripper_aperture_m": round(float(fr.left_hand.gripper_aperture_m), 5),
                "right_valid": bool(fr.right_hand.detected),
                "right_rel_pos_obj_to_ee_m": [round(float(v), 5) for v in rel_right],
                "right_quat_xyzw_obj_to_ee": _norm_quat(fr.right_hand.wrist_quat_xyzw_world),
                "right_gripper_aperture_m": round(float(fr.right_hand.gripper_aperture_m), 5),
            }
        )

    return {
        "schema": "egoannotate_object_centric_se3_v2",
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
    """Run exact-clock PyBullet physics validation & export compact binary 100 Hz controller bundles + bimanual SE(3)."""
    replay_root = out_dir / "robot_replay"
    replay_root.mkdir(parents=True, exist_ok=True)

    obj_se3 = build_object_centric_se3_trajectory(ir)
    obj_se3_path = replay_root / "object_centric_se3.json"
    obj_se3_path.write_text(json.dumps(obj_se3, separators=(",", ":")), encoding="utf-8")

    timestamps = np.asarray([fr.timestamp_s for fr in ir.frames], dtype=np.float64)
    per_emb: dict[str, Any] = {}
    any_sim_ready = False
    any_hw_ready = False
    all_blockers: set[str] = set()

    jobs: list[tuple[str, EmbodimentTrajectory, Path, dict[str, Any], float]] = []
    for emb_name, traj in retargeted.items():
        urdf_p, spec = _resolve_urdf_for_embodiment(emb_name, cfg)
        if urdf_p is None:
            continue
        arms = spec.get("arms") or []
        min_table_z = min((float(a.get("table_z_m", -0.10)) for a in arms), default=-0.10) - 0.05
        jobs.append((emb_name, traj, urdf_p, spec, min_table_z))

    def _run_job(job: tuple[str, EmbodimentTrajectory, Path, dict[str, Any], float]) -> dict[str, Any]:
        e_name, e_traj, u_p, e_spec, mtz = job
        return _validate_embodiment_with_dual_arm_support(
            emb_name=e_name,
            spec=e_spec,
            urdf_path=u_p,
            timestamps_s=timestamps,
            joint_names=e_traj.joint_names,
            qpos=e_traj.qpos,
            is_calibrated_metric=bool(ir.scale_provenance.is_calibrated_metric),
            scale_uncertainty_pct=float(ir.scale_provenance.scale_uncertainty_pct),
            control_hz=float(cfg.export.replay_control_hz),
            table_z_m=mtz,
        )

    n_workers = min(3, max(1, len(jobs)), max(1, os.cpu_count() or 2))
    if n_workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            job_results = list(pool.map(_run_job, jobs))
    else:
        job_results = [_run_job(j) for j in jobs]

    for (emb_name, traj, _urdf_p, _spec, _mtz), res in zip(jobs, job_results, strict=True):
        arrays = res.pop("_arrays")
        matched_cols = set(int(c) for c in res.pop("matched_source_cols", []))
        aux_cols = [c for c in range(len(traj.joint_names)) if c not in matched_cols]
        aux_joint_names = [traj.joint_names[c] for c in aux_cols]
        n_ctrl_steps = int(len(arrays["timestamps_s"]))
        if aux_cols and traj.qpos.shape[0] > 0:
            q_aux_raw = np.asarray(traj.qpos[:, aux_cols], dtype=np.float64)
            _, aux_pos, aux_vel, _, _ = resample_c2_controller_trajectory(
                timestamps,
                q_aux_raw,
                control_hz=float(cfg.export.replay_control_hz),
                condition_jitter=False,
            )
            aux_lo = np.min(q_aux_raw, axis=0)
            aux_hi = np.max(q_aux_raw, axis=0)
            aux_pos = np.clip(aux_pos, aux_lo[None, :], aux_hi[None, :])
        else:
            aux_pos = np.zeros((n_ctrl_steps, 0), dtype=np.float64)
            aux_vel = np.zeros((n_ctrl_steps, 0), dtype=np.float64)

        emb_dir = replay_root / emb_name
        emb_dir.mkdir(parents=True, exist_ok=True)

        # Area #1: lossless float64 compressed binary .npz (allow_pickle=False safe) + ROS2 metadata JSON
        npz_path = emb_dir / "controller_trajectory_100hz.npz"
        np.savez_compressed(
            npz_path,
            timestamps_s=np.asarray(arrays["timestamps_s"], dtype=np.float64),
            positions=np.asarray(arrays["positions"], dtype=np.float64),
            velocities=np.asarray(arrays["velocities"], dtype=np.float64),
            accelerations=np.asarray(arrays["accelerations"], dtype=np.float64),
            effort_nm=np.asarray(arrays["effort_nm"], dtype=np.float64),
            joint_names=np.asarray(res["urdf_joint_names"], dtype=str),
            aux_joint_names=np.asarray(aux_joint_names, dtype=str),
            aux_positions=np.asarray(aux_pos, dtype=np.float64),
            aux_velocities=np.asarray(aux_vel, dtype=np.float64),
            kp_nm_per_rad=np.asarray(res["impedance_gains"]["kp_nm_per_rad"], dtype=np.float64),
            kd_nms_per_rad=np.asarray(res["impedance_gains"]["kd_nms_per_rad"], dtype=np.float64),
            control_hz=np.asarray([res["control_hz"]], dtype=np.float64),
        )
        res["aux_joint_names"] = aux_joint_names
        meta_payload = {
            "schema": "ros2_joint_trajectory_v2",
            "episode_id": ir.episode_id,
            "embodiment": emb_name,
            "control_hz": res["control_hz"],
            "sim_hz": res["sim_hz"],
            "substeps_per_control_tick": res["substeps_per_control_tick"],
            "steps": res["steps"],
            "dtype": "float64",
            "pickle_free": True,
            "joint_names": res["urdf_joint_names"],
            "aux_joint_names": aux_joint_names,
            "validated_arms": res["validated_arms"],
            "checked_tcp_links": res["checked_tcp_links"],
            "impedance_gains": res["impedance_gains"],
            "trajectory_npz": npz_path.name,
            "safety_certificate": {
                "sim_replay_ready": res["sim_replay_ready"],
                "hardware_replay_ready": res["hardware_replay_ready"],
                "replay_blockers": res["replay_blockers"],
                "metrics": res["metrics"],
            },
        }
        meta_path = emb_dir / "controller_metadata.json"
        meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        res["controller_trajectory_npz"] = str(npz_path)
        res["controller_metadata_json"] = str(meta_path)
        per_emb[emb_name] = res
        if res["sim_replay_ready"]:
            any_sim_ready = True
        if res["hardware_replay_ready"]:
            any_hw_ready = True
        all_blockers.update(res["replay_blockers"])

    priv_ok = bool(
        ir.privacy_audit.get("privacy_pass", True)
        and int(ir.privacy_audit.get("verified_unblurred_faces", 0)) == 0
    )
    hand_vis_ok = bool(ir.quality.dimensions.hand_visibility >= 0.25)
    sim_passed_embs = sorted(k for k, v in per_emb.items() if v.get("sim_replay_ready"))
    sim_failed_embs = sorted(k for k, v in per_emb.items() if not v.get("sim_replay_ready"))
    all_sim_ready = bool(per_emb) and (len(sim_failed_embs) == 0)
    vla_ready = bool(priv_ok and hand_vis_ok and any_sim_ready)
    certificate = {
        "schema": "egoannotate_replay_certificate_v2",
        "episode_id": ir.episode_id,
        "vla_training_ready": vla_ready,
        "vla_training_ready_criteria": (
            "True iff privacy_pass=True (0 verified unblurred faces), hand_visibility>=0.25, "
            "and at least one URDF embodiment passes closed-loop PyBullet physics replay (sim_replay_ready=True)."
        ),
        "sim_replay_ready": any_sim_ready,
        "all_embodiments_sim_replay_ready": all_sim_ready,
        "sim_replay_passed_embodiments": sim_passed_embs,
        "sim_replay_failed_embodiments": sim_failed_embs,
        "hardware_replay_ready": any_hw_ready,
        "replay_blockers": sorted(all_blockers) if not any_hw_ready else [],
        "metric_definitions": {
            "max_conditioning_deviation_deg": "Max absolute joint-angle deviation (deg) between raw retargeted qpos and zero-phase Butterworth C2-conditioned controller qpos.",
            "self_collision_steps": "Count of checked PyBullet control steps where non-adjacent URDF link <collision> geometries penetrate by > 5 mm.",
            "table_violation_steps": "Count of checked PyBullet control steps where any TCP/leaf link Z drops below embodiment table_z_m.",
            "peak_torque_ratio": "Max over joints & timesteps of |applied_torque_nm| / urdf_effort_limit_nm.",
            "mean_tracking_error_deg": "Mean closed-loop position tracking error |q_sim - q_cmd| in degrees across all movable joints.",
        },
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
    live_object_rpy_deg: tuple[float, float, float] | None = None,
    allow_uncalibrated_sim: bool = False,
    export_npz: Path | None = None,
) -> dict[str, Any]:
    """Validate (and optionally 6-DoF bimanually object-pose warp) an exported episode for direct robot replay."""
    r_dir = Path(run_dir)
    cert_p = r_dir / "robot_replay" / "replay_certificate.json"
    obj_p = r_dir / "robot_replay" / "object_centric_se3.json"
    ir_p = r_dir / "parquet_json" / "episode_ir.json"

    if not ir_p.exists():
        raise FileNotFoundError(f"Episode IR not found under run_dir: {ir_p}")
    ir = EpisodeIR.model_validate_json(ir_p.read_text(encoding="utf-8"))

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
    arms_spec = spec.get("arms") or [{}]

    warped_to_live_object = False
    if live_object_xyz is not None:
        # Area #3c: 6-DoF rigid warp across ALL configured arms (single-arm or bimanual)
        obj_se3 = (
            json.loads(obj_p.read_text(encoding="utf-8"))
            if obj_p.exists()
            else build_object_centric_se3_trajectory(ir)
        )
        live_anchor = np.asarray(live_object_xyz, dtype=np.float64)
        rpy = live_object_rpy_deg if live_object_rpy_deg is not None else (0.0, 0.0, 0.0)
        r_live = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
        steps = obj_se3["steps"]

        arm_targets: dict[str, np.ndarray] = {}
        for arm_cfg in arms_spec:
            side = str(arm_cfg.get("side", "right"))
            side_key = f"{side}_rel_pos_obj_to_ee_m"
            rel_arr = np.asarray(
                [s.get(side_key, s["rel_pos_obj_to_ee_m"]) for s in steps],
                dtype=np.float64,
            )
            if len(rel_arr) >= 3:
                max_step_m = min(0.05, 1.4 * max(dt_s, 1e-3))
                for i in range(1, len(rel_arr)):
                    d = rel_arr[i] - rel_arr[i - 1]
                    dn = float(np.linalg.norm(d))
                    if dn > max_step_m:
                        rel_arr[i] = rel_arr[i - 1] + d * (max_step_m / dn)
                sample_hz = 1.0 / max(dt_s, 1e-4)
                if len(rel_arr) >= 15 and sample_hz > 8.0:
                    sos = butter(3, 3.0 / (0.5 * sample_hz), btype="low", output="sos")
                    rel_arr = sosfiltfilt(sos, rel_arr, axis=0, padlen=min(12, len(rel_arr) - 1))
            r_norm = np.linalg.norm(rel_arr, axis=1, keepdims=True)
            rel_arr = np.where(r_norm > 0.32, rel_arr * (0.32 / np.maximum(r_norm, 1e-6)), rel_arr)
            arm_targets[side] = (rel_arr @ r_live.T) + live_anchor[None, :]

        # Enforce bimanual minimum separation if both arms present
        bimanual_min_sep = float(spec.get("bimanual_min_sep_m", 0.08))
        if "left" in arm_targets and "right" in arm_targets:
            lt, rt = arm_targets["left"], arm_targets["right"]
            dist = np.linalg.norm(lt - rt, axis=1)
            too_close = dist < bimanual_min_sep
            if np.any(too_close):
                push = 0.5 * (bimanual_min_sep - dist[too_close])
                lt[too_close, 1] += push
                rt[too_close, 1] -= push

        _, chains = load_kinematic_chains(urdf_p)
        joint_names_all: list[str] = []
        q_blocks: list[np.ndarray] = []
        multi_arm = len(arms_spec) >= 2
        for arm_cfg in arms_spec:
            side = str(arm_cfg.get("side", "right"))
            chain = _select_arm_chain(chains, str(arm_cfg.get("ee_link", "auto")))
            targets = clamp_targets_to_workspace(arm_targets[side], chain)
            j_names, q_arm, _, _ = solve_arm_trajectory_ik(
                chain=chain,
                targets_base_m=targets,
                dt_s=dt_s,
                max_vel_radps=min(float(arm_cfg.get("max_joint_vel_radps", 2.0)), 1.9),
                enforce_limits=True,
                smooth_window=11,
                clamp_reach=True,
                ik_backend="auto",
            )
            if multi_arm:
                joint_names_all.extend(
                    [jn if jn.startswith(f"{side}_") else f"{side}_{jn}" for jn in j_names]
                )
            else:
                joint_names_all.extend(j_names)
            q_blocks.append(q_arm)

        joint_names = joint_names_all
        qpos = np.concatenate(q_blocks, axis=1)
        warped_to_live_object = True
    else:
        npz_p = r_dir / "robot_replay" / embodiment / "controller_trajectory_100hz.npz"
        json_p = r_dir / "robot_replay" / embodiment / "controller_trajectory_100hz.json"
        if npz_p.exists():
            data = np.load(npz_p, allow_pickle=False)
            timestamps = np.asarray(data["timestamps_s"], dtype=np.float64)
            qpos = np.asarray(data["positions"], dtype=np.float64)
            joint_names = [str(x) for x in data["joint_names"].tolist()]
        elif json_p.exists():
            ctrl = json.loads(json_p.read_text(encoding="utf-8"))
            joint_names = list(ctrl["joint_names"])
            pts = ctrl["points"]
            timestamps = np.asarray([float(p["time_from_start_s"]) for p in pts], dtype=np.float64)
            qpos = np.asarray([p["positions"] for p in pts], dtype=np.float64)
        else:
            raise FileNotFoundError(
                f"Controller trajectory not found at {npz_p}. Run pipeline with export_robot_replay=True first."
            )

    min_table_z = min((float(a.get("table_z_m", -0.10)) for a in arms_spec), default=-0.10) - 0.05
    res = _validate_embodiment_with_dual_arm_support(
        emb_name=embodiment,
        spec=spec,
        urdf_path=urdf_p.resolve(),
        timestamps_s=timestamps,
        joint_names=joint_names,
        qpos=qpos,
        is_calibrated_metric=bool(ir.scale_provenance.is_calibrated_metric),
        scale_uncertainty_pct=float(ir.scale_provenance.scale_uncertainty_pct),
        control_hz=control_hz,
        table_z_m=min_table_z,
    )
    arrays = res.pop("_arrays", None)
    res.pop("matched_source_cols", None)
    res["warped_to_live_object"] = warped_to_live_object
    res["live_object_xyz_m"] = list(live_object_xyz) if live_object_xyz is not None else None
    res["live_object_rpy_deg"] = list(live_object_rpy_deg) if live_object_rpy_deg is not None else None
    res["approved_for_execution"] = bool(
        res["hardware_replay_ready"] or (allow_uncalibrated_sim and res["sim_replay_ready"])
    )
    exported_path: str | None = None
    if export_npz is not None and res["approved_for_execution"] and arrays is not None:
        out_npz = Path(export_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_npz,
            timestamps_s=np.asarray(arrays["timestamps_s"], dtype=np.float64),
            positions=np.asarray(arrays["positions"], dtype=np.float64),
            velocities=np.asarray(arrays["velocities"], dtype=np.float64),
            accelerations=np.asarray(arrays["accelerations"], dtype=np.float64),
            effort_nm=np.asarray(arrays["effort_nm"], dtype=np.float64),
            joint_names=np.asarray(res["urdf_joint_names"], dtype=str),
            kp_nm_per_rad=np.asarray(res["impedance_gains"]["kp_nm_per_rad"], dtype=np.float64),
            kd_nms_per_rad=np.asarray(res["impedance_gains"]["kd_nms_per_rad"], dtype=np.float64),
            control_hz=np.asarray([res["control_hz"]], dtype=np.float64),
        )
        exported_path = str(out_npz)
    res["exported_npz"] = exported_path
    res["source_certificate"] = str(cert_p) if cert_p.exists() else None
    return res
