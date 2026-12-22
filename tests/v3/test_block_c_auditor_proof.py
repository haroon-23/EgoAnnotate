"""Block C verification: real MP4 packet PTS & visual checks, degradations ledger, strict IP gate & audit-bundle."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from src.egoannotate.audit_bundle import generate_audit_bundle
from src.egoannotate.cli import build_parser
from src.egoannotate.config import load_config
from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline


def test_c1_degradations_ledger_and_full_audit_bundle(tmp_path: Path) -> None:
    vp = tmp_path / "audit_clip.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30:duration=1.0",
         "-frames:v", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vp)],
        check=True,
    )
    cfg = load_config(profile="cpu_smoke")
    ep_dir = tmp_path / "ep_audit"
    rep = EgoAnnotateV3Pipeline(cfg=cfg).run_video(vp, ep_dir, episode_id="ep_audit", use_cache=False)
    assert "degradations" in rep and isinstance(rep["degradations"], list)
    card = json.loads((ep_dir / "dataset_card.json").read_text(encoding="utf-8"))
    assert "degradations" in card

    cert = generate_audit_bundle(ep_dir, commercial_strict=True, run_smoke_train=True)
    assert cert["automated_audit_passed"] is True, f"Audit bundle hard failures: {cert['hard_failures']}"
    assert cert["human_gold_calibration"]["g05_chirality"] == "UNVERIFIED_REQUIRES_HUMAN_GOLD"
    assert cert["human_gold_calibration"]["g18_gold_set"] == "UNVERIFIED_REQUIRES_HUMAN_GOLD"
    assert cert["checks"]["policy_gate"]["mp4_packet_monotonic"] is True
    assert cert["checks"]["policy_gate"]["visual_black_frames_sampled"] == 0
    assert cert["checks"]["groot_modality"]["passed"] is True
    assert cert["checks"]["commercial_strict_ip"]["passed"] is True
    assert (ep_dir / "AUDIT_CERTIFICATE.json").exists() and (ep_dir / "AUDIT_SUMMARY.md").exists()
    assert build_parser().parse_args(["audit-bundle", "ep", "--commercial-strict"]).command == "audit-bundle"
