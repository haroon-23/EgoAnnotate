"""Block D verification: storage tiers (minimal/standard/full), stage-major preflight/telemetry & container hygiene."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.egoannotate.batch_orchestrator import MultiGPUBatchOrchestrator
from src.egoannotate.cli import build_parser
from src.egoannotate.config import apply_export_tier, load_config
from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline


def test_d1_export_tiers_control_footprint_and_artifacts(tmp_path: Path) -> None:
    vp = tmp_path / "tier_clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=0.4",
         "-frames:v", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )
    cfg_min = apply_export_tier(load_config(profile="cpu_smoke"), "minimal")
    ep_min = tmp_path / "ep_minimal"
    EgoAnnotateV3Pipeline(cfg=cfg_min).run_video(vp, ep_min, episode_id="ep_min", use_cache=False)
    assert (ep_min / "lerobot_v3" / "meta" / "info.json").exists()
    assert (ep_min / "lerobot_v3" / "meta" / "relative_stats.json").exists()
    assert (ep_min / "dataset_card.json").exists()
    assert not (ep_min / "rlds").exists() and not (ep_min / "hdf5").exists() and not (ep_min / "ep_min.mcap").exists()

    cfg_std = apply_export_tier(load_config(profile="cpu_smoke"), "standard")
    assert cfg_std.export.formats == ["lerobot_v3", "mcap"] and cfg_std.export.export_robot_replay is True


def test_d2_stage_major_preflight_telemetry_and_dockerfiles(tmp_path: Path) -> None:
    good_vp = tmp_path / "good.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=0.4",
         "-frames:v", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(good_vp)],
        check=True,
    )
    corrupt_vp = tmp_path / "corrupt.mp4"
    corrupt_vp.write_bytes(b"not-a-valid-mp4-stream")

    out_dir = tmp_path / "batch_out"
    orch = MultiGPUBatchOrchestrator(out_root=out_dir, profile="cpu_smoke", max_gpus=1, stage_major=True, export_tier="minimal")
    res = orch.run_videos([good_vp, corrupt_vp])
    assert "corrupt" in res and "preflight_invalid_media" in res["corrupt"]["error"]
    assert "good" in res and res["good"].get("status") != "FAILED_DLQ"

    tel = json.loads((out_dir / "batch_telemetry.json").read_text(encoding="utf-8"))
    assert tel["stage_major"] is True and tel["export_tier"] == "minimal"
    assert tel["preflight_rejected"] == 1 and tel["total_video_duration_s"] > 0.0
    assert tel["gpu_hours_per_video_hour"] is not None

    assert Path("Dockerfile.gpu").exists() and "nvidia/cuda" in Path("Dockerfile.gpu").read_text(encoding="utf-8")
    assert Path("Dockerfile.cpu").exists() and "python:3.10-slim" in Path("Dockerfile.cpu").read_text(encoding="utf-8")
    p = build_parser()
    a = p.parse_args(["batch-gpu", "in", "--out", "out", "--stage-major", "--export-tier", "minimal"])
    assert a.stage_major is True and a.export_tier == "minimal"
