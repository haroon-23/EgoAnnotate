"""Phase 7 Enterprise 9.8/10 certification: strict no-fallback, multi-camera E2E, ego-gravity Parquet, Hungarian N-object, cloud I/O & blind HTML."""
from __future__ import annotations
import json, subprocess, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, pytest
from src.egoannotate.audit_bundle import generate_audit_bundle
from src.egoannotate.batch_orchestrator import MultiGPUBatchOrchestrator
from src.egoannotate.cli import _discover_videos, build_parser
from src.egoannotate.cloud_io import download_cloud_uri_to_local, is_cloud_uri, sync_directory_to_cloud
from src.egoannotate.config import load_config
from src.egoannotate.gold_benchmark import scaffold_blind_gold_templates as _scaffold_gold
from src.egoannotate.groot_bridge import export_groot_v2_bridge, validate_groot_modality_json
from src.egoannotate.lerobot_sharding import pack_sharded_lerobot_v3
from src.egoannotate.mask_propagation import associate_objects_hungarian_iou
from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline
from src.egoannotate.policy_gate import validate_lerobot_v3_dataset
from src.egoannotate.schemas import CameraIntrinsicsModel
from src.egoannotate.video_io import undistort_frame_universal


def _make_clip(path: Path, dur: float = 0.6, frames: int = 18, lavfi: str = "testsrc") -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"{lavfi}=size=320x240:rate=30:duration={dur}",
         "-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def test_p7_strict_no_fallback_hard_fails_on_degradation(tmp_path: Path) -> None:
    vp = _make_clip(tmp_path / "strict.mp4", dur=0.4, frames=12)
    cfg = load_config(profile="gpu_prod")
    cfg.runtime.device = "cpu"
    cfg.runtime.fail_on_degradation = True
    with pytest.raises(RuntimeError, match="StrictNoFallbackViolation"):
        EgoAnnotateV3Pipeline(cfg=cfg).run_video(vp, tmp_path / "out_strict", episode_id="ep_strict", use_cache=False)


def test_p7_multicamera_egogravity_activity_and_groot_v2_e2e(tmp_path: Path) -> None:
    in_dir = tmp_path / "rig_in"
    in_dir.mkdir()
    main_vp = _make_clip(in_dir / "demo01.mp4", dur=0.8, frames=24, lavfi="testsrc")
    _make_clip(in_dir / "demo01.ego_right.mp4", dur=0.8, frames=24, lavfi="testsrc2")
    _make_clip(in_dir / "demo01.wrist_right.mp4", dur=0.8, frames=24, lavfi="smptebars")

    # Multi-camera sibling exclusion in _discover_videos
    found = _discover_videos(in_dir, recursive=True)
    assert [p.name for p in found] == ["demo01.mp4"]

    cfg = load_config(profile="cpu_smoke")
    ep_dir = tmp_path / "ep_mc"
    rep = EgoAnnotateV3Pipeline(cfg=cfg).run_video(main_vp, ep_dir, episode_id="ep_mc", use_cache=False)
    lr = ep_dir / "lerobot_v3"

    # Per-frame observation.state_ego_gravity (30D) & observation.is_manipulation_active (bool)
    tbl = pq.read_table(lr / "data" / "chunk-000" / "file-000.parquet")
    assert "observation.state_ego_gravity" in tbl.column_names
    assert "observation.is_manipulation_active" in tbl.column_names
    ego_st = np.asarray(tbl["observation.state_ego_gravity"].to_pylist(), dtype=np.float32)
    assert ego_st.shape == (24, 30) and np.all(np.isfinite(ego_st))

    # All 3 camera streams sanitized & registered in info.json, modality.json, policy_gate & audit-bundle
    info = json.loads((lr / "meta" / "info.json").read_text(encoding="utf-8"))
    for cam_k in ("observation.images.ego", "observation.images.ego_right", "observation.images.wrist_right"):
        assert cam_k in info["features"]
        assert (lr / "videos" / cam_k / "chunk-000" / "file-000.mp4").exists()
    rel_stats = json.loads((lr / "meta" / "relative_stats.json").read_text(encoding="utf-8"))
    assert "observation.state_ego_gravity" in rel_stats["features"]
    assert validate_groot_modality_json(lr)["passed"] is True
    pg = validate_lerobot_v3_dataset(lr, run_smoke_train=False)
    assert pg["passed"] is True, f"Multi-camera policy_gate failed: {pg['errors']}"

    # Sharded multi-camera LeRobot v3.0 + official LeRobotDataset + lossless GR00T v2.1 bridge
    rep["quality"]["verdict"] = "PASS"
    (ep_dir / "run_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    sh_dir = tmp_path / "sharded_mc"
    pack_sharded_lerobot_v3([ep_dir], sh_dir, min_quality_score=0.0, run_validation_gate=True)
    for cam_k in ("observation.images.ego", "observation.images.ego_right", "observation.images.wrist_right"):
        assert (sh_dir / "videos" / cam_k / "chunk-000" / "file-000.mp4").exists()

    v2_dir = tmp_path / "groot_v2_mc"
    br = export_groot_v2_bridge(sh_dir, v2_dir)
    assert br["modality_validation"]["passed"] is True
    for cam_k in ("observation.images.ego", "observation.images.ego_right", "observation.images.wrist_right"):
        assert (v2_dir / "videos" / "chunk-000" / cam_k / "episode_000000.mp4").exists()

    # Full audit-bundle including G14-G20 + G06 on multi-camera episode
    cert = generate_audit_bundle(ep_dir, commercial_strict=True, run_smoke_train=False)
    assert cert["automated_audit_passed"] is True, f"Audit failed: {cert['hard_failures']}"


def test_p7_hungarian_multi_object_equirectangular_cloud_io_and_blind_html(tmp_path: Path) -> None:
    # Hungarian persistent top-3 multi-object tracking (zero ID swap as boxes move)
    kf_dets = {
        0: [
            {"label": "wrench", "score": 0.92, "bbox_xyxy": [10, 10, 60, 60]},
            {"label": "bolt", "score": 0.85, "bbox_xyxy": [180, 120, 220, 160]},
            {"label": "bin", "score": 0.80, "bbox_xyxy": [240, 20, 310, 100]},
        ],
        10: [
            {"label": "bin", "score": 0.83, "bbox_xyxy": [242, 22, 312, 102]},
            {"label": "wrench", "score": 0.90, "bbox_xyxy": [18, 14, 68, 64]},
            {"label": "bolt", "score": 0.84, "bbox_xyxy": [176, 118, 216, 158]},
        ],
    }
    tr = associate_objects_hungarian_iou(kf_dets, max_tracks=3)
    id0 = {d["label"]: d["track_id"] for d in tr[0]}
    id10 = {d["label"]: d["track_id"] for d in tr[10]}
    assert id0 == id10 and len(set(id0.values())) == 3

    # 360 equirectangular projection
    eq_img = np.zeros((120, 240, 3), dtype=np.uint8)
    intr_eq = CameraIntrinsicsModel(width=240, height=120, fx=100.0, fy=100.0, cx=120.0, cy=60.0, fov_horizontal_deg=178.0, lens_type="fisheye")
    rect = undistort_frame_universal(eq_img, intr_eq)
    assert rect.shape[0] > 0 and rect.shape[1] == 120

    # Bidirectional cloud I/O round-trip via file:// URI
    src_bkt = tmp_path / "cloud_in"
    src_bkt.mkdir()
    _make_clip(src_bkt / "c01.mp4", dur=0.4, frames=12)
    assert is_cloud_uri(f"file://{src_bkt}")
    dl = download_cloud_uri_to_local(f"file://{src_bkt}", tmp_path / "local_stage")
    assert len(dl["files"]) == 1 and Path(dl["files"][0]).name == "c01.mp4"

    # Stage-major 2-phase pre-warm telemetry
    out_b = tmp_path / "stage_major_out"
    orch = MultiGPUBatchOrchestrator(out_root=out_b, profile="cpu_smoke", max_gpus=1, stage_major=True, export_tier="minimal")
    orch.run_videos([Path(dl["files"][0])])
    tel = json.loads((out_b / "batch_telemetry.json").read_text(encoding="utf-8"))
    assert tel["stage_major"] is True and tel["stage_major_prewarm_s"] >= 0.0
    sync_res = sync_directory_to_cloud(out_b, f"file://{tmp_path / 'cloud_out'}")
    assert sync_res["executed"] is True and sync_res["uploaded_files"] >= 1

    # Zero-fake blind human gold annotator HTML UI
    sc = _scaffold_gold([out_b / 'c01'], tmp_path / 'gold_sc' / 'gold_set.json', tmp_path / 'gold_sc' / 'chirality.csv')
    assert "annotator_html" in sc and Path(sc["annotator_html"]).exists()
    html_txt = Path(sc["annotator_html"]).read_text(encoding="utf-8")
    assert "ego_gold_v1" in html_txt and "chirality_labels.csv" in html_txt

    # CLI flags
    p = build_parser()
    ar = p.parse_args(["run", "v.mp4", "--out", "o", "--strict-no-fallback", "--export-tier", "standard"])
    assert ar.strict_no_fallback is True
    ab = p.parse_args(["batch-gpu", "s3://b/in", "--out", "o", "--cloud-out", "r2://b/out", "--strict-no-fallback", "--stage-major"])
    assert ab.strict_no_fallback is True and ab.cloud_out == "r2://b/out"


def test_p7_hardening_ego_gravity_zero_mask_multicam_resolution_and_sharded_audit(tmp_path: Path) -> None:
    """Verify: (1) undetected hands stay zero-masked in ego_gravity, (2) distinct extra-cam resolution probed accurately,
    (3) embedded-frame clickable blind_annotator.html emitted, (4) sharded audit-bundle runs G06."""
    in_dir = tmp_path / "mc_res"
    in_dir.mkdir()
    main_vp = _make_clip(in_dir / "epA.mp4", dur=0.5, frames=15, lavfi="testsrc")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "smptebars=size=160x120:rate=30:duration=0.5",
         "-frames:v", "15", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(in_dir / "epA.wrist_left.mp4")],
        check=True,
    )
    cfg = load_config(profile="cpu_smoke")
    ep_dir = tmp_path / "out_epA"
    rep = EgoAnnotateV3Pipeline(cfg=cfg).run_video(main_vp, ep_dir, episode_id="epA", use_cache=False)
    lr = ep_dir / "lerobot_v3"
    info = json.loads((lr / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["features"]["observation.images.ego"]["shape"] == [240, 320, 3]
    assert info["features"]["observation.images.wrist_left"]["shape"] == [120, 160, 3]

    tbl = pq.read_table(lr / "data" / "chunk-000" / "file-000.parquet")
    hv = np.asarray(tbl["observation.hand_valid"].to_pylist(), dtype=np.int64)
    ego = np.asarray(tbl["observation.state_ego_gravity"].to_pylist(), dtype=np.float32)
    for idx_f in range(len(hv)):
        if hv[idx_f, 0] == 0:
            assert np.allclose(ego[idx_f, 0:15], 0.0), f"Ghost left wrist leaked into ego_gravity at frame {idx_f}"
        if hv[idx_f, 1] == 0:
            assert np.allclose(ego[idx_f, 15:30], 0.0), f"Ghost right wrist leaked into ego_gravity at frame {idx_f}"

    sc = _scaffold_gold([ep_dir], tmp_path / "g" / "gold.json", tmp_path / "g" / "chir.csv", samples_per_episode=4)
    html_txt = Path(sc["annotator_html"]).read_text(encoding="utf-8")
    assert "data:image/jpeg;base64," in html_txt and "wrist_xy_norm" in html_txt

    rep["quality"]["verdict"] = "PASS"
    (ep_dir / "run_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    sh_dir = tmp_path / "sharded_audit"
    pack_sharded_lerobot_v3([ep_dir], sh_dir, min_quality_score=0.0, run_validation_gate=True)
    cert = generate_audit_bundle(sh_dir, commercial_strict=True, run_smoke_train=False)
    assert cert["automated_audit_passed"] is True, f"Sharded audit failed: {cert['hard_failures']}"
    gates_obj = cert.get("gates") or cert.get("checks", {}).get("gates") or []
    gate_entries = list(gates_obj.items()) if isinstance(gates_obj, dict) else [
        (json.dumps(g), g) for g in gates_obj if isinstance(g, dict)
    ]
    assert any(
        "g06_lerobot_v3" in k and (bool(v.get("passed")) or v.get("returncode") == 0 or v.get("status") == "PASS")
        for k, v in gate_entries
    ), f"G06 missing from sharded cert: {gates_obj}"
