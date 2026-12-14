"""Block B verification: relative_stats.json (H=16), GR00T v2.1 bridge, LeRobot delta_timestamps, custom URDF onboarding & 16-step val."""
from __future__ import annotations
import json, subprocess
from pathlib import Path
import torch
from src.egoannotate.cli import build_parser
from src.egoannotate.config import load_config
from src.egoannotate.groot_bridge import export_groot_v2_bridge, validate_groot_modality_json
from src.egoannotate.lerobot_sharding import pack_sharded_lerobot_v3
from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline
from src.egoannotate.policy_train_v3 import run_policy_training_smoke
from src.egoannotate.urdf_onboarding import onboard_custom_urdf


def test_b1_relative_stats_groot_bridge_and_delta_timestamps(tmp_path: Path) -> None:
    vp = tmp_path / "b_clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=1.2",
         "-frames:v", "36", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )
    cfg = load_config(profile="cpu_smoke")
    cfg.export.formats = ["lerobot_v3"]
    cfg.export.emit_gate_artifacts = False
    cfg.export.export_robot_replay = False
    ep_dir = tmp_path / "ep_0"
    rep = EgoAnnotateV3Pipeline(cfg=cfg).run_video(vp, ep_dir, episode_id="ep_b1", use_cache=False)

    # Single-episode relative_stats.json + strict modality.json validation
    lr_single = ep_dir / "lerobot_v3"
    rel_single = json.loads((lr_single / "meta" / "relative_stats.json").read_text(encoding="utf-8"))
    assert rel_single["horizon"] == 16 and "action" in rel_single["features"] and "observation.state" in rel_single["features"]
    mod_val = validate_groot_modality_json(lr_single)
    assert mod_val["passed"] is True and mod_val["has_relative_stats"] is True

    # Sharded LeRobot v3.0 + relative_stats.json + official LeRobotDataset delta_timestamps
    rep["quality"]["verdict"] = "PASS"
    (ep_dir / "run_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    sh_dir = tmp_path / "sharded"
    pack_sharded_lerobot_v3([ep_dir], sh_dir, min_quality_score=0.0, run_validation_gate=True)
    assert (sh_dir / "meta" / "relative_stats.json").exists()
    assert validate_groot_modality_json(sh_dir)["passed"] is True

    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = LeRobotDataset(
        repo_id="local/block_b_dt",
        root=str(sh_dir),
        delta_timestamps={"observation.state": [-1.0 / 30.0, 0.0], "action": [0.0, 1.0 / 30.0, 2.0 / 30.0]},
        video_backend="pyav",
    )
    sample = ds[5]
    assert list(sample["observation.state"].shape) == [2, 30]
    assert list(sample["action"].shape) == [3, 30]

    # Lossless GR00T N1.7 v2.1 bridge
    v2_dir = tmp_path / "groot_v2"
    br = export_groot_v2_bridge(sh_dir, v2_dir)
    assert br["codebase_version"] == "v2.1" and br["episodes"] == 1 and br["modality_validation"]["passed"] is True
    assert (v2_dir / "meta" / "episodes.jsonl").exists() and (v2_dir / "meta" / "tasks.jsonl").exists()
    assert (v2_dir / "data" / "chunk-000" / "episode_000000.parquet").exists()
    assert (v2_dir / "videos" / "chunk-000" / "observation.images.ego" / "episode_000000.mp4").exists()

    # 16-step temporal train/val held-out action-chunk benchmark
    smoke = run_policy_training_smoke(sh_dir, chunk_size=16, epochs=6)
    assert smoke["finite_predictions"] is True and smoke["train_samples"] > 0 and smoke["val_samples"] > 0
    assert "val_initial_loss" in smoke and "val_final_loss" in smoke and "val_chunk_rmse" in smoke


def test_b2_custom_urdf_onboarding_and_pybullet_certification(tmp_path: Path) -> None:
    out_yaml = tmp_path / "custom_franka.yaml"
    res = onboard_custom_urdf(
        Path("configs/embodiments_v3/urdfs/franka_panda_7dof.urdf"),
        embodiment_name="customer_arm_7dof",
        out_yaml=out_yaml,
        table_z_m=0.0,
    )
    assert res["onboard_certified"] is True
    assert res["audit"]["actuated_joints"] >= 7 and res["audit"]["links_with_inertial"] >= 7
    assert out_yaml.exists()
    p = build_parser()
    assert p.parse_args(["export-groot-v2", "ds", "--out", "v2"]).command == "export-groot-v2"
    assert p.parse_args(["onboard-urdf", "r.urdf"]).command == "onboard-urdf"
