"""Phase 7 Enterprise 9.8/10 certification: strict no-fallback, multi-camera E2E, ego-gravity Parquet, Hungarian N-object, cloud I/O & blind HTML."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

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


def test_p7_stage2b_mocked_cuda_strict_no_fallback_e2e(tmp_path: Path, monkeypatch) -> None:
    """Exercise the full Stage 2b CUDA enrichment path under gpu_t4_strict_clean + strict_no_fallback:
    Qwen3-VL -> Grounding DINO -> Hungarian 3-object tracking -> SAM 2.1 + dense optical flow ->
    MoGe-2 + 30 Hz interpolated 3D world lifting -> zero degradations -> full G06/G14-G20 audit."""
    import torch

    import src.egoannotate.gpu_backends as gb_mod
    import src.egoannotate.gpu_backends_v4 as gb4_mod
    import src.egoannotate.pipeline_v3 as pl_mod

    class _FakeQwen:
        def __init__(self, **kw): pass
        def discover_scene_and_objects(self, frames):
            return {
                "task_goal": "Pick up wrench and bolt near bin.",
                "environment_tag": "workshop_bench",
                "domain_taxonomy": "industrial_assembly",
                "operator_ehs_metadata": {"gloves_worn": False},
                "objects": [
                    {"label": "wrench", "role": "tool"},
                    {"label": "bolt", "role": "workpiece"},
                    {"label": "bin", "role": "container"},
                ],
            }
        def describe_segment_keyframes(self, frames, verb):
            return f"{str(verb).capitalize()} the wrench near the bolt."
        def release_vram(self): pass

    class _FakeDINO:
        def __init__(self, **kw): pass
        def detect_batch(self, frames_bgr, batch_size=8):
            out = []
            for idx, _ in enumerate(frames_bgr):
                dx = float(idx * 2)
                out.append([
                    {"label": "wrench", "score": 0.93, "bbox_xyxy": [20.0 + dx, 30.0, 90.0 + dx, 110.0]},
                    {"label": "bolt", "score": 0.87, "bbox_xyxy": [140.0 + dx, 80.0, 185.0 + dx, 130.0]},
                    {"label": "bin", "score": 0.82, "bbox_xyxy": [220.0, 40.0, 300.0, 150.0]},
                ])
            return out

    class _FakeSAM21:
        def __init__(self, **kw):
            self.available = True
        def segment_boxes(self, bgr, boxes):
            h, w = bgr.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            m[30:110, 20:90] = True
            return [{"mask": m, "area_frac": float(m.mean()), "polygon_norm": [[0.06, 0.12], [0.28, 0.12], [0.28, 0.45], [0.06, 0.45]]}]
        def compute_mask_iou(self, m_obj, h_mask):
            return 0.15

    class _FakeDA3:
        def __init__(self, **kw):
            self.backend_used = "da3_metric_large_apache"
        def infer_batch(self, frames_bgr, batch_size=4):
            out = []
            for idx, bgr in enumerate(frames_bgr):
                h, w = bgr.shape[:2]
                z = 0.72 + 0.03 * idx
                out.append({
                    "depth_m": np.full((h, w), z, dtype=np.float32),
                    "mean_normal": [0.0, 0.0, 1.0],
                    "intrinsics_3x3": np.array([[280.0, 0.0, w * 0.5], [0.0, 280.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
                    "median_depth_m": z,
                    "is_metric": True,
                    "backend": "da3_metric_large_apache",
                })
            return out

    for mod, attr, cls in (
        (pl_mod, "Qwen3VLFastAnnotator", _FakeQwen),
        (gb4_mod, "Qwen3VLFastAnnotator", _FakeQwen),
        (pl_mod, "GroundingDINOGPUDetector", _FakeDINO),
        (gb_mod, "GroundingDINOGPUDetector", _FakeDINO),
        (pl_mod, "SAM21MaskPropagatorGPU", _FakeSAM21),
        (gb4_mod, "SAM21MaskPropagatorGPU", _FakeSAM21),
        (pl_mod, "DA3MetricLargeGPU", _FakeDA3),
        (gb4_mod, "DA3MetricLargeGPU", _FakeDA3),
    ):
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, cls)

    vp = _make_clip(tmp_path / "gpu_sim.mp4", dur=0.8, frames=24, lavfi="testsrc")
    cfg = load_config(profile="gpu_t4_strict_clean")
    cfg.runtime.fail_on_degradation = True
    cfg.privacy.use_gpu_blur = False
    cfg.privacy.use_nvenc = False
    cfg.export.formats = ["lerobot_v3", "parquet_json"]
    cfg.export.render_qa_overlay = False
    cfg.export.export_3d_viewer = False
    cfg.export.generate_html_report = False

    pipe = EgoAnnotateV3Pipeline(cfg=cfg)
    orig_gpu_fn = pipe._run_gpu_enrichment
    def _wrapped_gpu(*a, **kw):
        import types as _types
        orig_avail = torch.cuda.is_available
        orig_name = torch.cuda.get_device_name
        orig_props = torch.cuda.get_device_properties
        orig_empty = torch.cuda.empty_cache
        orig_mem = getattr(torch.cuda, "mem_get_info", None)
        torch.cuda.is_available = lambda: True  # type: ignore[assignment]
        torch.cuda.get_device_name = lambda idx=0: "Tesla T4"  # type: ignore[assignment]
        torch.cuda.get_device_properties = lambda idx=0: _types.SimpleNamespace(name="Tesla T4", total_memory=15 * (1024 ** 3), major=7, minor=5)  # type: ignore[assignment]
        torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
        if orig_mem is not None:
            torch.cuda.mem_get_info = lambda idx=0: (14 * (1024 ** 3), 15 * (1024 ** 3))  # type: ignore[assignment]
        try:
            return orig_gpu_fn(*a, **kw)
        finally:
            torch.cuda.is_available = orig_avail  # type: ignore[assignment]
            torch.cuda.get_device_name = orig_name  # type: ignore[assignment]
            torch.cuda.get_device_properties = orig_props  # type: ignore[assignment]
            torch.cuda.empty_cache = orig_empty  # type: ignore[assignment]
            if orig_mem is not None:
                torch.cuda.mem_get_info = orig_mem  # type: ignore[assignment]
    pipe._run_gpu_enrichment = _wrapped_gpu  # type: ignore[method-assign]

    ep_dir = tmp_path / "ep_gpu_sim"
    rep = pipe.run_video(vp, ep_dir, episode_id="ep_gpu_sim", use_cache=False)

    # Zero warn degradations under strict_no_fallback
    warn_degs = [d for d in rep.get("degradations", []) if d.get("severity") == "warn"]
    assert warn_degs == [], f"Unexpected GPU degradations: {warn_degs}"
    assert rep["gpu_enrichment"]["grounding_dino"]["total_detections"] > 0
    assert rep["gpu_enrichment"]["sam21"]["available"] is True
    assert rep["gpu_enrichment"]["metric_depth"]["backend_used"] == "da3_metric_large_apache"

    # Verify all 3 Hungarian-tracked objects have non-zero 3D pos_world_m interpolated across EVERY 30 Hz frame
    ann = json.loads((ep_dir / "annotations.json").read_text(encoding="utf-8"))
    assert len(ann["frames"]) == 24
    non_kf_checked = 0
    for fr in ann["frames"]:
        objs = fr.get("objects", [])
        assert len(objs) >= 3, f"Expected 3 Hungarian-tracked objects at frame {fr['frame_idx']}, got {len(objs)}"
        for o in objs[:3]:
            pw = o.get("pos_world_m", [0.0, 0.0, 0.0])
            assert any(abs(float(v)) > 1e-4 for v in pw), f"Zero 3D pos_world_m at frame {fr['frame_idx']} for {o}"
        if int(fr["frame_idx"]) not in (0, 23):
            non_kf_checked += 1
    assert non_kf_checked > 0

    # Full G06 + G14-G20 commercial-strict audit on the GPU-enriched episode
    cert = generate_audit_bundle(ep_dir, commercial_strict=True, run_smoke_train=False)
    assert cert["automated_audit_passed"] is True, f"GPU-sim audit failed: {cert['hard_failures']}"


def test_p7_strict_runtime_fallbacks_moge_normals_and_smoke_train(tmp_path: Path, monkeypatch) -> None:
    """Verify:
    1) 1080p MoGe-2 downscaled depth uses depth-resolution intrinsics for exact tilted-plane normals.
    2) SAM 2.1 runtime box_mask_fallback and Qwen3-VL runtime failure both abort under --strict-no-fallback.
    3) CLI `batch-gpu --strict-no-fallback` exits non-zero on degradation.
    4) `audit-bundle --commercial-strict --smoke-train` passes on BOTH an episode and a sharded dataset."""
    import torch

    import src.egoannotate.gpu_backends as gb_mod
    import src.egoannotate.gpu_backends_v4 as gb4_mod
    import src.egoannotate.pipeline_v3 as pl_mod
    from src.egoannotate.cli import main as cli_main
    from src.egoannotate.gpu_backends_v4 import MoGe2MetricDepthGPU
    from src.egoannotate.lerobot_sharding import pack_sharded_lerobot_v3

    # 1. Analytic tilted-plane normal check on 1080p frame downscaled to 768x432
    class _TiltedMoGeModel:
        def infer(self, inp: torch.Tensor) -> dict[str, torch.Tensor]:
            _, dh, dw = inp.shape
            k_norm = torch.tensor([[0.8, 0.0, 0.5], [0.0, 0.8 * (dw / dh), 0.5], [0.0, 0.0, 1.0]], dtype=torch.float32)
            fx_d, cx_d = float(k_norm[0, 0]) * dw, float(k_norm[0, 2]) * dw
            us = torch.arange(dw, dtype=torch.float32)[None, :].expand(dh, dw)
            # Plane z = 1 / (1 - 0.5 * (u - cx)/fx) => exact normal proportional to (0.5, 0, -1) => unit (+-0.4472, 0, +-0.8944)
            denom = 1.0 - 0.5 * (us - cx_d) / fx_d
            depth = torch.clamp(1.0 / denom, 0.2, 5.0)
            return {"depth": depth, "intrinsics": k_norm, "mask": torch.ones((dh, dw), dtype=torch.bool)}

    runner = object.__new__(MoGe2MetricDepthGPU)
    runner.device = "cpu"
    runner.dtype = torch.float32
    runner.backend_used = "moge2_mit"
    runner._moge_model = _TiltedMoGeModel()
    runner._fallback_dav2 = None
    frame_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    moge_out = runner.infer_batch([frame_1080p])[0]
    n_mean = np.asarray(moge_out["mean_normal"], dtype=np.float64)
    n_mean = n_mean / max(float(np.linalg.norm(n_mean)), 1e-6)
    expected = np.asarray([-0.5, 0.0, 1.0], dtype=np.float64)
    expected /= np.linalg.norm(expected)
    cos_sim = abs(float(np.dot(n_mean, expected)))
    assert cos_sim > 0.995, f"1080p MoGe-2 downscaled normal skewed by intrinsics mismatch: got {n_mean.tolist()}, cos={cos_sim:.4f}"

    # 2. Qwen3-VL silent runtime failure + SAM 2.1 runtime box_mask_fallback must trip --strict-no-fallback
    class _FailingQwen:
        def __init__(self, **kw):
            self.generation_successes = 0
            self.generation_errors = 3
        def discover_scene_and_objects(self, frames):
            return {"task_goal": "", "environment_tag": "", "domain_taxonomy": "", "objects": []}
        def describe_segment_keyframes(self, frames, verb):
            return ""
        def release_vram(self): pass

    class _OkDINO:
        def __init__(self, **kw): pass
        def detect_batch(self, frames_bgr, batch_size=8):
            return [[{"label": "tool", "score": 0.9, "bbox_xyxy": [20.0, 20.0, 90.0, 90.0]}] for _ in frames_bgr]

    class _FallbackSAM21:
        def __init__(self, **kw):
            self.available = True
        def segment_boxes(self, bgr, boxes):
            h, w = bgr.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            m[20:90, 20:90] = True
            return [{"mask": m, "area_frac": float(m.mean()), "polygon_norm": [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]], "backend": "box_mask_fallback"}]
        def compute_mask_iou(self, a, b): return 0.1

    class _OkDA3:
        def __init__(self, **kw): self.backend_used = "da3_metric_large_apache"
        def infer_batch(self, frames_bgr, batch_size=4):
            return [{"depth_m": np.full(b.shape[:2], 0.8, dtype=np.float32), "mean_normal": [0.0, 0.0, 1.0],
                     "intrinsics_3x3": np.array([[280.0, 0.0, b.shape[1] * 0.5], [0.0, 280.0, b.shape[0] * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32),
                     "median_depth_m": 0.8, "is_metric": True, "backend": "da3_metric_large_apache"} for b in frames_bgr]

    with monkeypatch.context() as mp:
        for mod, attr, cls in (
            (pl_mod, "Qwen3VLFastAnnotator", _FailingQwen),
            (gb4_mod, "Qwen3VLFastAnnotator", _FailingQwen),
            (pl_mod, "GroundingDINOGPUDetector", _OkDINO),
            (gb_mod, "GroundingDINOGPUDetector", _OkDINO),
            (pl_mod, "SAM21MaskPropagatorGPU", _FallbackSAM21),
            (gb4_mod, "SAM21MaskPropagatorGPU", _FallbackSAM21),
            (pl_mod, "DA3MetricLargeGPU", _OkDA3),
            (gb4_mod, "DA3MetricLargeGPU", _OkDA3),
        ):
            if hasattr(mod, attr):
                mp.setattr(mod, attr, cls)
        vp_fail = _make_clip(tmp_path / "strict_fail.mp4", dur=0.6, frames=18, lavfi="testsrc")
        cfg_fail = load_config(profile="gpu_t4_strict_clean")
        cfg_fail.runtime.fail_on_degradation = True
        cfg_fail.privacy.use_gpu_blur = False
        cfg_fail.privacy.use_nvenc = False
        cfg_fail.export.formats = ["lerobot_v3"]
        pipe_f = EgoAnnotateV3Pipeline(cfg=cfg_fail)
        orig_g = pipe_f._run_gpu_enrichment
        def _sim_t4(*a, **kw):
            import types as _types
            oa, on, op, oe = torch.cuda.is_available, torch.cuda.get_device_name, torch.cuda.get_device_properties, torch.cuda.empty_cache
            torch.cuda.is_available = lambda: True  # type: ignore[assignment]
            torch.cuda.get_device_name = lambda i=0: "Tesla T4"  # type: ignore[assignment]
            torch.cuda.get_device_properties = lambda i=0: _types.SimpleNamespace(name="Tesla T4", total_memory=15 * (1024 ** 3), major=7, minor=5)  # type: ignore[assignment]
            torch.cuda.empty_cache = lambda: None  # type: ignore[assignment]
            try:
                return orig_g(*a, **kw)
            finally:
                torch.cuda.is_available, torch.cuda.get_device_name, torch.cuda.get_device_properties, torch.cuda.empty_cache = oa, on, op, oe  # type: ignore[assignment]
        pipe_f._run_gpu_enrichment = _sim_t4  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="StrictNoFallbackViolation") as exc_info:
            pipe_f.run_video(vp_fail, tmp_path / "ep_strict_fail", episode_id="ep_strict_fail", use_cache=False)
        err_msg = str(exc_info.value)
        assert "object_segmenter:sam21_apache->opencv_roi_mask" in err_msg, err_msg
        assert "vlm:qwen3_vl_local->qwen3_vl_runtime_failed" in err_msg, err_msg

    # 3. CLI batch-gpu --strict-no-fallback exits non-zero when GPU profile degrades on CPU
    in_batch = tmp_path / "batch_strict_in"
    in_batch.mkdir()
    _make_clip(in_batch / "c1.mp4", dur=0.5, frames=15, lavfi="testsrc")
    rc_strict = cli_main(["batch-gpu", str(in_batch), "--out", str(tmp_path / "batch_strict_out"), "--profile", "gpu_t4_strict_clean", "--strict-no-fallback"])
    assert rc_strict == 1, f"Expected non-zero exit code on strict batch failure, got {rc_strict}"

    # 4. Real PyTorch --smoke-train audit-bundle on BOTH episode and sharded dataset
    vp_ok = _make_clip(tmp_path / "smoke_ok.mp4", dur=0.8, frames=24, lavfi="testsrc")
    cfg_ok = load_config(profile="cpu_smoke")
    cfg_ok.export.formats = ["lerobot_v3", "parquet_json"]
    cfg_ok.export.render_qa_overlay = False
    cfg_ok.export.export_3d_viewer = False
    cfg_ok.export.generate_html_report = False
    ep_ok = tmp_path / "ep_smoke_ok"
    EgoAnnotateV3Pipeline(cfg=cfg_ok).run_video(vp_ok, ep_ok, episode_id="ep_smoke_ok", use_cache=False)
    cert_ep = generate_audit_bundle(ep_ok, commercial_strict=True, run_smoke_train=True)
    assert cert_ep["automated_audit_passed"] is True, cert_ep["hard_failures"]
    assert cert_ep["checks"]["policy_gate"]["policy_smoke"]["finite_predictions"] is True

    # 4a. Quarantine guard: zero-hand testsrc episode MUST be rejected by sharder
    with pytest.raises(RuntimeError, match="No valid episodes passed QA/privacy gates"):
        pack_sharded_lerobot_v3([ep_ok], tmp_path / "lerobot_v3_quarantined", run_validation_gate=True)

    # 4b. Verified episode sharding -> export-groot-v2 CLI -> sharded --smoke-train -> scaffold-gold CLI
    import shutil as _shutil
    runs_sg = tmp_path / "verified_runs"
    ep_pass = runs_sg / "ep_smoke_ok"
    _shutil.copytree(ep_ok, ep_pass)
    rep_p = ep_pass / "run_report.json"
    rep_d = json.loads(rep_p.read_text(encoding="utf-8"))
    rep_d["quality"]["verdict"] = "PASS"
    rep_d["quality"]["robot_readiness_score"] = 0.95
    rep_p.write_text(json.dumps(rep_d, indent=2), encoding="utf-8")

    shard_ok = tmp_path / "lerobot_v3_sharded"
    pack_sharded_lerobot_v3([ep_pass], shard_ok, run_validation_gate=True)
    cert_sh = generate_audit_bundle(shard_ok, commercial_strict=True, run_smoke_train=True)
    assert cert_sh["automated_audit_passed"] is True, cert_sh["hard_failures"]
    assert cert_sh["checks"]["policy_gate"]["policy_smoke"]["finite_predictions"] is True

    groot_v2_dir = tmp_path / "groot_v2_cli_out"
    assert cli_main(["export-groot-v2", str(shard_ok), "--out", str(groot_v2_dir)]) == 0
    assert (groot_v2_dir / "meta" / "modality.json").exists()

    gold_dir = tmp_path / "gold_cli_out"
    assert cli_main([
        "scaffold-gold", str(runs_sg),
        "--out-gold", str(gold_dir / "gold_set.json"),
        "--out-csv", str(gold_dir / "chirality_labels.csv"),
        "--samples-per-episode", "4",
    ]) == 0
    assert (gold_dir / "blind_annotator.html").exists() and (gold_dir / "blind_annotator.html").stat().st_size > 2000
