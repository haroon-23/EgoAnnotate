"""1-command customer URDF onboarding: XML inertia/collision audit, YAML synthesis & 240 Hz PyBullet certification."""
from __future__ import annotations
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
import numpy as np
import yaml
from src.egoannotate.ik_batched import compute_chain_reach_bounds, solve_arm_trajectory_ik_batched
from src.egoannotate.replay_controller import validate_trajectory_physics_replay
from src.egoannotate.retargeting_v3 import load_kinematic_chains


def onboard_custom_urdf(
    urdf_path: Path,
    *,
    embodiment_name: str | None = None,
    out_yaml: Path | None = None,
    table_z_m: float = 0.0,
) -> dict[str, Any]:
    """Audit any customer robot URDF, generate its embodiment YAML, and certify via 240 Hz PyBullet replay."""
    up = Path(urdf_path).resolve()
    if not up.exists():
        raise FileNotFoundError(f"URDF not found: {up}")
    root_el = ET.parse(up).getroot()
    robot_name = str(root_el.attrib.get("name", up.stem))
    name = embodiment_name or robot_name.lower().replace(" ", "_").replace("-", "_")

    links = root_el.findall("link")
    joints = root_el.findall("joint")
    links_with_inertial = [lk.attrib.get("name", "") for lk in links if lk.find("inertial") is not None]
    links_with_collision = [lk.attrib.get("name", "") for lk in links if lk.find("collision") is not None]
    actuated_joints = [j for j in joints if str(j.attrib.get("type", "fixed")).lower() in ("revolute", "continuous", "prismatic")]

    _, chains = load_kinematic_chains(up)
    if not chains:
        raise ValueError(f"No kinematic chains found in URDF: {up}")

    # Pick up to 2 longest actuated chains (detect dual-arm vs single-arm automatically)
    ranked = sorted(
        [(ee, ch, sum(1 for j in ch if j.joint_type in ("revolute", "continuous", "prismatic"))) for ee, ch in chains.items()],
        key=lambda x: x[2],
        reverse=True,
    )
    active_chains = [item for item in ranked if item[2] >= 3]
    if not active_chains:
        active_chains = [ranked[0]]

    # Separate left/right chains if dual-arm naming is present
    left_ch = next((x for x in active_chains if "left" in x[0].lower() or "_l_" in x[0].lower()), None)
    right_ch = next((x for x in active_chains if "right" in x[0].lower() or "_r_" in x[0].lower()), None)
    arms_spec: list[dict[str, Any]] = []
    selected_chains: list[tuple[str, str, list[Any]]] = []
    if left_ch is not None and right_ch is not None and left_ch[0] != right_ch[0]:
        selected_chains = [("left", left_ch[0], left_ch[1]), ("right", right_ch[0], right_ch[1])]
    else:
        selected_chains = [("right", active_chains[0][0], active_chains[0][1])]

    q_blocks: list[np.ndarray] = []
    joint_names: list[str] = []
    for side, ee_link, ch in selected_chains:
        anchor, min_r, max_r = compute_chain_reach_bounds(ch)
        center = anchor + np.array([0.45 * max_r, 0.0, max(0.20, 0.25 * max_r)], dtype=np.float32)
        arms_spec.append({
            "side": side,
            "ee_link": ee_link,
            "workspace_center_m": [round(float(v), 3) for v in center],
            "workspace_scale": 0.65,
            "table_z_m": float(table_z_m),
            "max_joint_vel_radps": 1.8,
        })
        t = np.linspace(0.0, 1.0, 30)
        targets = np.stack([
            center[0] + 0.04 * np.sin(2.0 * np.pi * t),
            center[1] + 0.04 * np.cos(2.0 * np.pi * t),
            np.maximum(center[2] + 0.03 * np.sin(np.pi * t), float(table_z_m) + 0.08),
        ], axis=1).astype(np.float32)
        q_arm, _, _, _ = solve_arm_trajectory_ik_batched(ch, targets, dt_s=1.0 / 30.0, max_vel_radps=1.8, table_z_m=table_z_m)
        q_blocks.append(q_arm)
        joint_names.extend([f"{side}_{j.name}" for j in ch if j.joint_type in ("revolute", "continuous", "prismatic")])

    yaml_spec = {
        "name": name,
        "urdf_path": str(up),
        "bimanual_min_sep_m": 0.08,
        "arms": arms_spec,
        "gripper": {"min_opening_m": 0.0, "max_opening_m": 0.08},
    }
    if out_yaml is not None:
        out_yaml.parent.mkdir(parents=True, exist_ok=True)
        out_yaml.write_text(yaml.safe_dump(yaml_spec, sort_keys=False), encoding="utf-8")

    # Certify via real 240 Hz PyBullet physics replay
    q_full = np.concatenate(q_blocks, axis=1).astype(np.float64)
    ts = np.arange(q_full.shape[0], dtype=np.float64) / 30.0
    replay = validate_trajectory_physics_replay(
        emb_name=name,
        urdf_path=up,
        timestamps_s=ts,
        joint_names=joint_names,
        qpos=q_full,
        is_calibrated_metric=True,
        scale_uncertainty_pct=2.0,
        control_hz=100.0,
        table_z_m=table_z_m,
    )
    return {
        "embodiment_name": name,
        "urdf_path": str(up),
        "yaml_written": str(out_yaml) if out_yaml else None,
        "audit": {
            "total_links": len(links),
            "links_with_inertial": len(links_with_inertial),
            "links_with_collision": len(links_with_collision),
            "actuated_joints": len(actuated_joints),
            "detected_arms": len(arms_spec),
            "ee_links": [a["ee_link"] for a in arms_spec],
        },
        "pybullet_replay": replay,
        "onboard_certified": bool((replay.get("passed", replay.get("replay_pass", replay.get("sim_replay_ready", False)))) and len(links_with_inertial) > 0),
    }
