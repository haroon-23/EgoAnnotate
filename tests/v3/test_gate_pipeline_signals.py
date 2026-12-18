"""Fast signal-level tests for the unified GPU gate-artifact pipeline (g01-g21)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest

from src.egoannotate.config import load_config
from src.egoannotate.exporters_v3 import export_all_formats
from src.egoannotate.gate_artifacts import (
    DEFAULT_GATE_ROBOTS,
    _apply_chirality_swap_guard,
    compute_code_tree_sha256,
    finalize_gate_reports_and_deliverables,
    load_and_validate_consent,
    prepare_annotations_and_retargeting,
)
from src.egoannotate.perception_hands_rtmw import RTMWWholeBodyHandTracker
from src.egoannotate.schemas import (
    AtomicActionSegment,
    CameraIntrinsicsModel,
    CameraWorldPose,
    EpisodeIR,
    EpisodeQualityReport,
    FrameAnnotation,
    HandState,
    HierarchicalLanguage,
    QualityDimensionScores,
    ScaleProvenance,
    SceneGraphSummary,
    TactileHandChannel,
    UpperBodyState,
    VideoMetadata,
)


def _make_synthetic_video(path: Path, n_frames: int = 45, fps: float = 30.0) -> Path:
    w, h = 320, 180
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", f"{fps:.3f}", "-i", "-",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
        "-pix_fmt", "yuv420p", "-an", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(n_frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :, 0] = (40 + i * 3) % 255
        img[:, :, 1] = 80
        cv2.circle(img, (60 + i * 4, 90 + int(20 * np.sin(i * 0.2))), 16, (0, 220, 255), -1)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def _make_hand(side: str, t: float, x_base: float, y_base: float, z_base: float) -> HandState:
    wx = x_base + 0.08 * np.sin(t * 2.5)
    wy = y_base + 0.06 * np.cos(t * 2.1)
    wz = z_base + 0.04 * np.sin(t * 1.7)
    lm2 = [[round(160.0 + wx * 120.0 + k * 0.8, 2), round(90.0 + wy * 100.0 + k * 0.5, 2)] for k in range(21)]
    lm3 = [[round(wx + k * 0.004, 5), round(wy + k * 0.002, 5), round(wz + k * 0.001, 5)] for k in range(21)]
    ang = 0.25 * np.sin(t * 1.9)
    c, s = float(np.cos(ang)), float(np.sin(ang))
    rot6 = [c, s, 0.0, -s, c, 0.0]
    quat = [0.0, 0.0, float(np.sin(ang * 0.5)), float(np.cos(ang * 0.5))]
    curls = [round(float(0.35 + 0.25 * np.sin(t * 2.0 + k * 0.4)), 4) for k in range(5)]
    ap = round(float(0.045 + 0.025 * np.cos(t * 2.3)), 5)
    return HandState(
        handedness=side,
        detected=True,
        confidence=0.92,
        visibility=0.95,
        truncated=False,
        landmarks_2d_px=lm2,
        landmarks_3d_cam_m=lm3,
        landmarks_3d_world_m=lm3,
        wrist_pos_cam_m=[wx, wy, wz],
        wrist_pos_world_m=[wx, wy, wz],
        wrist_quat_xyzw_world=quat,
        wrist_rot6d_world=rot6,
        fingertips_world_m=[lm3[4], lm3[8], lm3[12], lm3[16], lm3[20]],
        gripper_aperture_m=ap,
        finger_curls_5d=curls,
    )


def _make_episode_ir(video_path: Path, n_frames: int = 45, fps: float = 30.0) -> EpisodeIR:
    frames: list[FrameAnnotation] = []
    for i in range(n_frames):
        t = i / fps
        lh = _make_hand("left", t, -0.18, 0.05, 0.42)
        rh = _make_hand("right", t, 0.18, -0.05, 0.46)
        cam = CameraWorldPose(
            pos_world_m=[0.01 * np.sin(t), 0.01 * np.cos(t), 0.005 * t],
            quat_xyzw_world=[0.0, 0.0, float(np.sin(0.05 * t)), float(np.cos(0.05 * t))],
            tracking_ok=True,
            inlier_count=120,
        )
        frames.append(
            FrameAnnotation(
                frame_idx=i,
                timestamp_s=round(t, 6),
                sharpness_laplacian=150.0,
                mean_luma=120.0,
                camera_pose=cam,
                left_hand=lh,
                right_hand=rh,
                upper_body=UpperBodyState(detected=True, confidence=0.88),
                tactile_left=TactileHandChannel(contact_prob=0.8 if i % 6 < 3 else 0.1, normal_force_proxy_01=0.4),
                tactile_right=TactileHandChannel(contact_prob=0.7 if i % 5 < 3 else 0.2, normal_force_proxy_01=0.5),
                proprio_valid=True,
                canonical_delta_action=[0.001 * np.sin(t + k) for k in range(16)],
            )
        )
    segs = [
        AtomicActionSegment(
            segment_id=0, start_frame=0, end_frame=21, start_s=0.0, end_s=0.7,
            verb="grasp", acting_hand="right", semantic_description="Grasp industrial workpiece",
        ),
        AtomicActionSegment(
            segment_id=1, start_frame=22, end_frame=n_frames - 1, start_s=0.7333, end_s=(n_frames - 1) / fps,
            verb="place", acting_hand="bimanual", semantic_description="Position industrial workpiece",
        ),
    ]
    return EpisodeIR(
        episode_id="unit_test_ep",
        created_utc="2026-11-27T00:00:00+00:00",
        profile_used="gpu_prod",
        device_used="cuda",
        video=VideoMetadata(
            video_path=str(video_path),
            video_sha256="0" * 64,
            width=320,
            height=180,
            source_fps=fps,
            processing_fps=fps,
            total_frames=n_frames,
            processed_frames=n_frames,
            duration_s=round(n_frames / fps, 4),
            is_full_video_processed=True,
            intrinsics=CameraIntrinsicsModel(width=320, height=180, fx=272.0, fy=272.0, cx=160.0, cy=90.0, fov_horizontal_deg=60.0),
        ),
        scale_provenance=ScaleProvenance(scale_meters_per_unit=1.0, scale_source="metric_depth_and_palm_prior", scale_uncertainty_pct=6.5, is_calibrated_metric=False),
        frames=frames,
        segments=segs,
        language=HierarchicalLanguage(task_goal="Assemble workpiece", vlm_backend="qwen3_vl_local", model_id="Qwen/Qwen3-VL-4B-Instruct"),
        scene_graph=SceneGraphSummary(),
        quality=EpisodeQualityReport(dimensions=QualityDimensionScores(hand_visibility=0.95, pose_tracking_confidence=0.92, motion_blur_quality=0.9, slam_stability=0.9, scale_confidence=0.85, occlusion_score=0.9, lighting_quality=0.9, task_coverage=0.95, semantic_geometry_agreement=0.9, trajectory_plausibility=0.92), robot_readiness_score=0.9, verdict="PASS"),
    )


@pytest.fixture(scope="module")
def built_gate_episode(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("gate_ep_fixture")
    vid = _make_synthetic_video(base / "unit_test_ep.mp4", n_frames=45, fps=30.0)
    out_dir = base / "out" / "unit_test_ep"
    ir = _make_episode_ir(vid, n_frames=45, fps=30.0)
    cfg = load_config(profile="cpu_smoke")
    cfg.export.formats = ["lerobot_v3", "hdf5"]
    cfg.privacy.use_nvenc = False
    cfg.privacy.use_gpu_blur = False
    prepared = prepare_annotations_and_retargeting(ir, out_dir)
    exp = export_all_formats(ir, {}, vid, out_dir, cfg)
    finalize_gate_reports_and_deliverables(ir, prepared, vid, out_dir, exp["lerobot_v3"], cfg)
    return out_dir, vid


def test_signal_simcc_upper_body_confidence_clamped() -> None:
    intr = CameraIntrinsicsModel(width=1280, height=720, fx=900.0, fy=900.0, cx=640.0, cy=360.0, fov_horizontal_deg=70.0)
    tracker = object.__new__(RTMWWholeBodyHandTracker)
    tracker.intrinsics = intr
    kpts = np.zeros((133, 2), dtype=np.float32)
    scores = np.full((133,), 1.08, dtype=np.float32)
    body = tracker._build_upper_body(kpts, scores)
    assert body.detected is True
    assert 0.0 <= body.confidence <= 1.0


def test_signal_chirality_swap_guard_eliminates_midclip_swaps() -> None:
    frames = [
        {"frame_idx": 0, "left_hand": {"handedness": "Left", "landmarks": [{"x": 0.25}]}, "right_hand": {"handedness": "Right", "landmarks": [{"x": 0.75}]}},
        {"frame_idx": 1, "left_hand": {"handedness": "Left", "landmarks": [{"x": 0.74}]}, "right_hand": {"handedness": "Right", "landmarks": [{"x": 0.26}]}},
    ]
    fixed, swaps = _apply_chirality_swap_guard(frames)
    assert swaps == 1
    assert abs(fixed[1]["left_hand"]["landmarks"][0]["x"] - 0.26) < 1e-6
    assert abs(fixed[1]["right_hand"]["landmarks"][0]["x"] - 0.74) < 1e-6


def test_signal_segment_normalization_enforces_min_duration_and_source(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    ann = json.loads((out_dir / "annotations.json").read_text(encoding="utf-8"))
    segs = ann["segments"]
    assert len(segs) >= 1
    assert all(s["caption_source"] in ("vlm", "template") for s in segs)
    assert all(float(s["end_s"]) - float(s["start_s"]) >= 0.50 for s in segs)


def test_signal_lerobot_action_variance_and_hand_valid_mask(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    tbl = pq.read_table(out_dir / "lerobot_v3" / "data" / "chunk-000" / "file-000.parquet")
    state = np.asarray(tbl.column("observation.state").to_pylist(), dtype=np.float64)
    action = np.asarray(tbl.column("action").to_pylist(), dtype=np.float64)
    hand_valid = np.asarray(tbl.column("observation.hand_valid").to_pylist(), dtype=np.int64)
    assert float(np.mean(np.all(hand_valid > 0, axis=1))) == 1.0
    assert float(np.var(state[:, 0])) > 1e-5
    assert float(np.var(action[:, 0])) > 1e-6


def test_signal_state_action_delta_residual_within_tolerance(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    tbl = pq.read_table(out_dir / "lerobot_v3" / "data" / "chunk-000" / "file-000.parquet")
    state = np.asarray(tbl.column("observation.state").to_pylist(), dtype=np.float64)
    action = np.asarray(tbl.column("action").to_pylist(), dtype=np.float64)
    delta_residual = float(np.mean(np.abs(action[:-1, :3] - (state[1:, :3] - state[:-1, :3]))))
    assert delta_residual < 1e-5


def test_signal_lerobot_v3_has_no_v2_jsonl_leftovers(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    meta = out_dir / "lerobot_v3" / "meta"
    assert not (meta / "episodes.jsonl").exists()
    assert not (meta / "tasks.jsonl").exists()
    assert (meta / "tasks.parquet").exists()


def test_signal_hdf5_gzip_compression_and_storage_budget(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    h5_p = out_dir / "episode_canonical.h5"
    with h5py.File(h5_p, "r") as hf:
        assert "obs" in hf and "image" in hf["obs"]
        ds = hf["obs"]["image"]
        assert ds.compression == "gzip"
        dur_hr = ds.shape[0] / 30.0 / 3600.0
        mb_per_hr = (h5_p.stat().st_size / (1024.0 * 1024.0)) / dur_hr
        assert mb_per_hr < 500.0


def test_signal_four_robot_fk_residuals_and_urdf_limits(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    q_doc = json.loads((out_dir / "quality.json").read_text(encoding="utf-8"))
    for rb in DEFAULT_GATE_ROBOTS:
        z = np.load(out_dir / "embodiments" / rb / "trajectory.npz", allow_pickle=False)
        assert z["q"].shape[0] == 45
        assert np.isfinite(z["q"]).all()
        assert q_doc["robots"][rb]["fk_pos_residual_p95_mm"] >= 0.0
        assert q_doc["robots"][rb]["max_joint_vel_rad_s"] > 0.0


def test_signal_mujoco_dynamic_replay_tracking_and_collisions(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    phys = json.loads((out_dir / "physics_verification.json").read_text(encoding="utf-8"))
    assert phys["passed"] is True
    assert phys["self_collision_frames"] == 0
    assert phys["joint_tracking_error_p95_deg"] <= 3.5


def test_signal_cross_report_parity_gate_g14(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    res = subprocess.run([sys.executable, "gates/g14_cross_report_parity.py", str(out_dir)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_signal_semantic_video_distinctness_gate_g15(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    res = subprocess.run([sys.executable, "gates/g15_semantic_video_distinctness.py", str(out_dir)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_signal_metadata_flag_parity_gate_g17(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    res = subprocess.run([sys.executable, "gates/g17_metadata_flag_parity.py", str(out_dir)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_signal_stale_artifact_chain_gate_g19(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    res = subprocess.run([sys.executable, "gates/g19_stale_artifact_chain.py", str(out_dir), "--repo", "."], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_signal_four_robot_independent_fk_gate_g20(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, _ = built_gate_episode
    res = subprocess.run([sys.executable, "gates/g20_four_robot_independent.py", str(out_dir), "--repo", "."], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_signal_integration_invariants_gate_g13(built_gate_episode: tuple[Path, Path]) -> None:
    out_dir, vid = built_gate_episode
    res = subprocess.run([sys.executable, "gates/g13_integration_invariants.py", str(out_dir), str(vid)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stdout + res.stderr


def test_signal_dpdp_consent_manifest_validation() -> None:
    doc, _ = load_and_validate_consent(None, Path("."))
    assert doc["consent_id"] == "SCREU-IND-2026-BATCH01"
    assert doc["subject_acknowledged"] is True
    assert len(compute_code_tree_sha256(Path("."))) == 64
