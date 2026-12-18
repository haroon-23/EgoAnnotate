"""Phase 5 verification: GPU SLAM/PGO, dense 30 Hz mask propagation, 6-DoF IK, gold benchmark, cloud sync & Foxglove MCAP."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from src.egoannotate.cli import build_parser
from src.egoannotate.cloud_io import sync_directory_to_cloud
from src.egoannotate.config import load_config
from src.egoannotate.exporters_v3 import export_mcap_ros2
from src.egoannotate.gold_benchmark import evaluate_episode_against_gold, scaffold_blind_gold_templates
from src.egoannotate.ik_batched import solve_arm_trajectory_ik_batched
from src.egoannotate.mask_propagation import propagate_masks_dense_30hz
from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline
from src.egoannotate.quality import score_episode_quality
from src.egoannotate.retargeting_v3 import load_kinematic_chains
from src.egoannotate.schemas import (
    CameraIntrinsicsModel,
    CameraWorldPose,
    EpisodeIR,
    FrameAnnotation,
    HandState,
    HierarchicalLanguage,
    ManipulatedObjectState,
    ScaleProvenance,
    VideoMetadata,
)
from src.egoannotate.slam_gpu import LoopClosureEdge, optimize_pose_graph_bundle_adjustment


def test_upgrade1_se3_pose_graph_reduces_loop_drift_and_updates_hands() -> None:
    n = 40
    frames = [
        FrameAnnotation(
            frame_idx=i, timestamp_s=round(i / 30.0, 5),
            camera_pose=CameraWorldPose(pos_world_m=[0.40 * i / (n - 1), 0.20 * i / (n - 1), 0.0], tracking_ok=True),
            right_hand=HandState(
                handedness="right", detected=True,
                wrist_pos_world_m=[0.40 * i / (n - 1) + 0.25, 0.20 * i / (n - 1), 0.30],
                fingertips_world_m=[[0.40 * i / (n - 1) + 0.30, 0.20 * i / (n - 1), 0.32]] * 5,
            ),
        )
        for i in range(n)
    ]
    res = optimize_pose_graph_bundle_adjustment(frames, [LoopClosureEdge(0, n - 1, (0.0, 0.0, 0.0))])
    assert res["pose_graph_applied"] is True and res["solver_cost_after"] < res["solver_cost_before"]
    assert float(np.linalg.norm(frames[-1].camera_pose.pos_world_m)) < 0.08
    assert abs(frames[-1].right_hand.wrist_pos_world_m[0] - (frames[-1].camera_pose.pos_world_m[0] + 0.25)) < 1e-3


def test_upgrade2_dense_30hz_optical_flow_mask_propagation(tmp_path: Path) -> None:
    vid = tmp_path / "moving_box.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 180))
    frames = []
    for i in range(15):
        img = np.full((180, 320, 3), 30, dtype=np.uint8)
        cx = 70 + i * 5
        cv2.rectangle(img, (cx - 20, 60), (cx + 20, 120), (220, 180, 40), -1)
        writer.write(img)
        frames.append(FrameAnnotation(
            frame_idx=i, timestamp_s=round(i / 30.0, 5),
            right_hand=HandState(handedness="right", detected=True, landmarks_2d_px=[[float(cx), 90.0]] * 21),
            objects=[ManipulatedObjectState(track_id=1, label="box", score=0.95, bbox_xyxy=[float(cx - 20), 60.0, float(cx + 20), 120.0])],
        ))
    writer.release()
    seed = [[50 / 320, 60 / 180], [90 / 320, 60 / 180], [90 / 320, 120 / 180], [50 / 320, 120 / 180]]
    stats = propagate_masks_dense_30hz(frames, {0: (0.0417, 0.5, seed)}, video_path=vid, img_width=320, img_height=180)
    assert stats["frames_propagated"] == 15 and stats["coverage_ratio"] == 1.0
    x0 = float(np.mean([p[0] for p in frames[0].objects[0].mask_polygon_norm]))
    x1 = float(np.mean([p[0] for p in frames[-1].objects[0].mask_polygon_norm]))
    assert x1 > x0 + 0.08


def test_upgrade3_constrained_6dof_ik_table_barrier_and_smoothness() -> None:
    _, chains = load_kinematic_chains(Path("configs/embodiments_v3/urdfs/franka_panda_7dof.urdf"))
    chain = next(iter(chains.values()))
    t = np.linspace(0.0, 2.0, 60)
    targets = np.stack([0.42 + 0.06 * np.sin(1.5 * t), 0.08 * np.cos(1.2 * t), 0.25 + 0.04 * np.sin(t)], axis=1).astype(np.float32)
    quats = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (60, 1))
    q3, _, _, _ = solve_arm_trajectory_ik_batched(chain, targets, dt_s=1.0 / 30.0, max_vel_radps=1.8, table_z_m=0.05)
    q6, ee, err_mm, _ = solve_arm_trajectory_ik_batched(
        chain, targets, dt_s=1.0 / 30.0, max_vel_radps=1.8, table_z_m=0.05,
        target_quats_xyzw=quats, orientation_weight=0.08, temporal_smooth_weight=0.08,
    )
    assert q6.shape == (60, 7) and float(np.max(np.abs(q6 - q3))) > 1e-3
    assert float(np.mean(err_mm)) < 15.0 and float(np.min(ee[:, 2])) >= 0.05
    assert float(np.max(np.abs(np.diff(q6, axis=0)) * 30.0)) <= 1.85


def test_upgrade4_blind_gold_scaffolder_and_benchmark_evaluator(tmp_path: Path) -> None:
    vp = tmp_path / "gold_clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=0.4",
         "-frames:v", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )
    cfg = load_config(profile="cpu_smoke")
    cfg.export.formats = ["lerobot_v3", "parquet_json"]
    cfg.export.emit_gate_artifacts = False
    cfg.export.export_robot_replay = False
    ep_dir = tmp_path / "runs" / "ep_gold"
    EgoAnnotateV3Pipeline(cfg=cfg).run_video(vp, ep_dir, episode_id="ep_gold", use_cache=False)
    gold_p, csv_p = tmp_path / "gold_set.json", tmp_path / "chirality.csv"
    sc = scaffold_blind_gold_templates([ep_dir], gold_p, csv_p, samples_per_episode=6)
    assert sc["episodes_scaffolded"] == 1 and sc["frames_sampled"] == 6
    view = json.loads((ep_dir / "pipeline_eval_view.json").read_text(encoding="utf-8"))
    gold = json.loads(gold_p.read_text(encoding="utf-8"))
    gold["episodes"]["ep_gold"]["caption_ratings"] = [{"segment_index": s["index"], "caption": s["caption"], "correct": True} for s in view["segments"][:3]]
    gold_p.write_text(json.dumps(gold, indent=2), encoding="utf-8")
    ev = evaluate_episode_against_gold(ep_dir, gold_p)
    assert ev["calibrated"] is True and ev["metrics"]["caption_accuracy"] == 1.0


def test_upgrade5_strict_clean_profile_cloud_sync_and_foxglove_mcap(tmp_path: Path) -> None:
    cfg_clean = load_config(profile="gpu_prod_strict_clean")
    assert cfg_clean.perception.hand_backend == "mediapipe_hands" and cfg_clean.runtime.allow_non_commercial_plugins is False
    src_dir = tmp_path / "dataset"; src_dir.mkdir(); (src_dir / "info.json").write_text('{"ok": true}', encoding="utf-8")
    dry = sync_directory_to_cloud(src_dir, "r2://screu-datasets/v1/batch01", dry_run=True)
    assert dry["dry_run"] is True and dry["total_files"] == 1 and dry["files"][0]["sha256"]
    dst_local = tmp_path / "cloud_mirror"
    synced = sync_directory_to_cloud(src_dir, f"file://{dst_local}", dry_run=False)
    assert synced["executed"] is True and (dst_local / "cloud_sync_manifest.json").exists()
    ir = EpisodeIR(
        schema_version="4.0.0", episode_id="fg_ep", created_utc="2026-12-10T00:00:00Z", profile_used="cpu_smoke", device_used="cpu",
        video=VideoMetadata(video_path="fg.mp4", video_sha256="0" * 64, width=320, height=240, source_fps=30.0, processing_fps=30.0, total_frames=5, processed_frames=5, duration_s=5 / 30.0,
                            intrinsics=CameraIntrinsicsModel(fx=250.0, fy=250.0, cx=160.0, cy=120.0, width=320, height=240, fov_horizontal_deg=65.0)),
        scale_provenance=ScaleProvenance(scale_meters_per_unit=1.0, scale_source="anthropometric_palm_prior_only", scale_uncertainty_pct=12.0),
        frames=[FrameAnnotation(frame_idx=i, timestamp_s=i / 30.0, right_hand=HandState(handedness="right", detected=True, wrist_pos_world_m=[0.3, 0.0, 0.3])) for i in range(5)],
        language=HierarchicalLanguage(task_goal="Test Foxglove MCAP.", vlm_backend="geometric_grounded", model_id="geometric_grounded"),
        quality=score_episode_quality([], [], ScaleProvenance(scale_meters_per_unit=1.0, scale_source="anthropometric_palm_prior_only", scale_uncertainty_pct=12.0), cfg_clean.quality),
    )
    mcap_res = export_mcap_ros2(ir, tmp_path)
    assert mcap_res["messages"] == 5 and "/tf" in mcap_res["topics"] and "/hands/scene_update" in mcap_res["topics"] and mcap_res["total_mcap_records"] == 15
    parser = build_parser()
    assert parser.parse_args(["scaffold-gold", "runs"]).command == "scaffold-gold"
    assert parser.parse_args(["benchmark-gold", "ep", "--gold", "g.json"]).command == "benchmark-gold"
    assert parser.parse_args(["sync-cloud", "ds", "--dest", "s3://b/k", "--dry-run"]).command == "sync-cloud"
