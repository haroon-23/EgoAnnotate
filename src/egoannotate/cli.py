"""Unified commercial CLI (`egoannotate`) for single-video, multi-GPU batch, Ray, sharding & QA."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from src.egoannotate.api import annotate_video, export_qa_artifacts, validate_robot_replay, verify_policy_training
from src.egoannotate.batch_orchestrator import MultiGPUBatchOrchestrator
from src.egoannotate.lerobot_sharding import pack_sharded_lerobot_v3
from src.egoannotate.observability import configure_json_logging
from src.egoannotate.policy_gate import validate_lerobot_v3_dataset
from src.egoannotate.queue_worker import JobQueueStore, create_worker_app
from src.egoannotate.ray_pipeline import RayStreamingOrchestrator
from src.egoannotate.registry import REGISTRY

_PLUGIN_MODULES = (
    "src.egoannotate.geometry_world",
    "src.egoannotate.slam_gpu",
    "src.egoannotate.perception_hands_egohand",
    "src.egoannotate.v2a_groot_harness",
    "src.egoannotate.gpu_backends_v4",
    "src.egoannotate.perception_hands",
    "src.egoannotate.perception_hands_rtmw",
    "src.egoannotate.perception_objects",
    "src.egoannotate.semantics",
)


_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def _discover_videos(directory: Path, *, recursive: bool = True) -> list[Path]:
    it = directory.rglob("*") if recursive else directory.glob("*")
    _EXTRA_CAM_SUFFIXES = (".ego_right", "_ego_right", ".wrist_left", "_wrist_left", ".wrist_right", "_wrist_right", ".overhead", "_overhead")
    return [vp for vp in (sorted(p for p in it if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)) if not any(vp.stem.lower().endswith(sfx) for sfx in _EXTRA_CAM_SUFFIXES)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="egoannotate",
        description="EgoAnnotate v4: Commercial egocentric video to robot-ready VLA data pipeline.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Process a complete video end-to-end (frames 0..N-1).")
    p_run.add_argument("video", type=Path)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--profile", default="auto", choices=["auto", "cpu_smoke", "gpu_prod", "gpu_prod_strict_clean", "gpu_t4_strict_clean", "gpu_v5_sota"])
    p_run.add_argument("--config", type=Path, default=None)
    p_run.add_argument("--tactile", type=Path, default=None, help="Optional hardware tactile CSV/HDF5 stream.")
    p_run.add_argument("--calibration", type=Path, default=None, help="Optional calibrated camera intrinsics YAML.")
    p_run.add_argument("--metric-depth", type=Path, default=None, help="Optional aligned metric depth stack (.npy/.npz/.h5) or PNG dir.")
    p_run.add_argument("--imu", type=Path, default=None, help="Optional synchronized hardware IMU CSV/JSONL stream.")
    p_run.add_argument("--consent-manifest", type=Path, default=None, help="DPDP/GDPR consent manifest JSON.")
    p_run.add_argument("--episode-id", default=None)
    p_run.add_argument("--export-tier", default="full", choices=["train_only", "qa_sample", "minimal", "standard", "full"])
    p_run.add_argument("--strict-no-fallback", action="store_true")
    p_run.add_argument("--no-qa", action="store_true")

    p_batch = sub.add_parser("batch", help="Enqueue a directory of videos into SQLite queue and process.")
    p_batch.add_argument("input_dir", type=Path)
    p_batch.add_argument("--out", type=Path, required=True)
    p_batch.add_argument("--db", type=Path, default=Path("egoannotate_jobs.db"))
    p_batch.add_argument("--profile", default="auto")
    p_batch.add_argument("--workers", type=int, default=1)
    p_batch.add_argument("--enqueue-only", action="store_true")

    p_bgpu = sub.add_parser(
        "batch-gpu",
        help="Run persistent multi-GPU worker pool with 6-state ledger, DLQ retry, and optional LeRobot v3 sharding.",
    )
    p_bgpu.add_argument("input_dir", type=str, help="Local directory/video or cloud URI (s3://, r2://, gs://, file://).")
    p_bgpu.add_argument("--out", type=Path, required=True)
    p_bgpu.add_argument("--profile", default="gpu_prod", choices=["auto", "cpu_smoke", "gpu_prod", "gpu_prod_strict_clean", "gpu_t4_strict_clean", "gpu_v5_sota"])
    p_bgpu.add_argument("--max-gpus", type=int, default=None)
    p_bgpu.add_argument("--shard-lerobot", action="store_true")
    p_bgpu.add_argument("--consent-manifest", type=Path, default=None)
    p_bgpu.add_argument("--export-tier", default="full", choices=["train_only", "qa_sample", "minimal", "standard", "full"])
    p_bgpu.add_argument("--stage-major", action="store_true")
    p_bgpu.add_argument("--max-clip-s", type=float, default=None)
    p_bgpu.add_argument("--strict-no-fallback", action="store_true")
    p_bgpu.add_argument("--cloud-out", type=str, default=None, help="Optional s3://, r2://, gs://, or file:// destination URI.")

    p_ray = sub.add_parser(
        "ray-batch",
        help="Run 5-actor-pool Ray Data streaming batch (falls back to MultiGPUBatchOrchestrator).",
    )
    p_ray.add_argument("input_dir", type=Path)
    p_ray.add_argument("--out", type=Path, required=True)
    p_ray.add_argument("--profile", default="gpu_prod", choices=["auto", "cpu_smoke", "gpu_prod", "gpu_prod_strict_clean", "gpu_t4_strict_clean", "gpu_v5_sota"])
    p_ray.add_argument("--concurrency", type=int, default=2)
    p_ray.add_argument("--no-shard", action="store_true")

    p_shard = sub.add_parser(
        "shard-lerobot",
        help="Atomically pack verified episode outputs into a multi-episode sharded LeRobotDataset v3.0.",
    )
    p_shard.add_argument("runs_dir", type=Path)
    p_shard.add_argument("--out", type=Path, required=True)
    p_shard.add_argument("--max-frames-per-shard", type=int, default=50000)
    p_shard.add_argument("--min-quality", type=float, default=0.0)
    p_shard.add_argument("--skip-gate", action="store_true")
    p_shard.add_argument("--ledger", type=Path, default=None)

    p_val = sub.add_parser(
        "validate-dataset",
        help="Run Layer 7 policy-readiness gate on a single- or multi-episode LeRobot v3.0 dataset.",
    )
    p_val.add_argument("lerobot_dir", type=Path)
    p_val.add_argument("--epochs", type=int, default=4)
    p_val.add_argument("--no-smoke", action="store_true")

    p_worker = sub.add_parser("worker", help="Launch FastAPI REST worker service.")
    p_worker.add_argument("--db", type=Path, default=Path("egoannotate_jobs.db"))
    p_worker.add_argument("--host", default="127.0.0.1")
    p_worker.add_argument("--port", type=int, default=8080)

    p_qa = sub.add_parser("export-qa", help="Generate qa_report.html, viewer_3d.html, and full qa_overlay.mp4.")
    p_qa.add_argument("run_dir", type=Path)
    p_qa.add_argument("--no-overlay", action="store_true")

    p_train = sub.add_parser("train-smoke", help="Run PyTorch action-chunk policy smoke training on LeRobot v3 export.")
    p_train.add_argument("lerobot_dir", type=Path)
    p_train.add_argument("--epochs", type=int, default=6)

    p_rep = sub.add_parser("replay", help="Run 240 Hz PyBullet physics safety check & optional live object-pose zero-shot warp.")
    p_rep.add_argument("run_dir", type=Path)
    p_rep.add_argument("--embodiment", default="franka_panda")
    p_rep.add_argument("--hz", type=float, default=100.0)
    p_rep.add_argument("--live-object-xyz", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    p_rep.add_argument("--live-object-rpy-deg", type=float, nargs=3, default=None, metavar=("R", "P", "Y"))
    p_rep.add_argument("--allow-uncalibrated-sim", action="store_true")
    p_rep.add_argument("--export-npz", type=Path, default=None, help="Save approved 100 Hz float64 trajectory .npz.")

    p_sg = sub.add_parser("scaffold-gold", help="Generate blind G18 gold_set.json and G05 chirality_labels.csv templates.")
    p_sg.add_argument("runs_dir", type=Path); p_sg.add_argument("--out-gold", type=Path, default=Path("data/gold_set_template.json"))
    p_sg.add_argument("--out-csv", type=Path, default=Path("data/chirality_labels_template.csv")); p_sg.add_argument("--samples-per-episode", type=int, default=20)
    p_bg = sub.add_parser("benchmark-gold", help="Evaluate an episode against a blind human-labelled gold set (G05/G18).")
    p_bg.add_argument("episode_dir", type=Path); p_bg.add_argument("--gold", type=Path, required=True)
    p_sy = sub.add_parser("sync-cloud", help="Sync a local dataset directory to s3://, r2://, gs://, or file:// with SHA-256 manifest.")
    p_sy.add_argument("local_dir", type=Path); p_sy.add_argument("--dest", required=True); p_sy.add_argument("--dry-run", action="store_true")
    p_gv2 = sub.add_parser("export-groot-v2", help="Losslessly bridge a LeRobot v3.0 dataset into GR00T N1.7 v2.1 layout.")
    p_gv2.add_argument("lerobot_v3_dir", type=Path); p_gv2.add_argument("--out", type=Path, required=True)
    p_v2a = sub.add_parser("v2a-benchmark", help="Run visuomotor Video-to-Action chunking benchmark & emit GR00T N1.7 training bundle.")
    p_v2a.add_argument("lerobot_v3_dir", type=Path); p_v2a.add_argument("--out", type=Path, required=True)
    p_v2a.add_argument("--backend", default="local_v2a_chunk", choices=("local_v2a_chunk", "groot_n17"))
    p_v2a.add_argument("--epochs", type=int, default=8); p_v2a.add_argument("--horizon", type=int, default=16)
    p_urdf = sub.add_parser("onboard-urdf", help="Audit any customer robot URDF, emit embodiment YAML & certify via 240 Hz PyBullet.")
    p_urdf.add_argument("urdf_path", type=Path); p_urdf.add_argument("--name", default=None)
    p_urdf.add_argument("--out-yaml", type=Path, default=None); p_urdf.add_argument("--table-z", type=float, default=0.0)
    p_ab = sub.add_parser("audit-bundle", help="Generate tamper-evident AUDIT_CERTIFICATE.json & AUDIT_SUMMARY.md across G01-G21.")
    p_ab.add_argument("target_dir", type=Path); p_ab.add_argument("--gold", type=Path, default=None)
    p_ab.add_argument("--labels-csv", type=Path, default=None); p_ab.add_argument("--commercial-strict", action="store_true")
    p_ab.add_argument("--smoke-train", action="store_true")
    sub.add_parser("audit-licenses", help="Print JSON commercial license audit of all registered plugins.")
    sub.add_parser("doctor", help="Run pre-flight environment, GPU, FFmpeg/NVENC, URDF, and license diagnostics.")
    return p


def main(argv: list[str] | None = None) -> int:
    configure_json_logging()
    args = build_parser().parse_args(argv)

    if args.command == "run":
        import os as _os
        _prev_tier = _os.environ.get("EGOANNOTATE_EXPORT_TIER")
        _prev_snf = _os.environ.get("EGOANNOTATE_STRICT_NO_FALLBACK")
        if args.export_tier != "full":
            _os.environ["EGOANNOTATE_EXPORT_TIER"] = args.export_tier
        if args.strict_no_fallback:
            _os.environ["EGOANNOTATE_STRICT_NO_FALLBACK"] = "1"
        try:
            report = annotate_video(
            args.video,
            args.out,
            profile=args.profile,
            config_path=args.config,
            external_tactile_path=args.tactile,
            calibration_yaml=args.calibration,
            metric_depth_path=args.metric_depth,
            imu_path=args.imu,
            consent_manifest_path=args.consent_manifest,
            episode_id=args.episode_id,
            generate_qa_artifacts=(not args.no_qa) and (args.export_tier not in ("minimal", "train_only")),
        )
        finally:
            if _prev_tier is None:
                _os.environ.pop("EGOANNOTATE_EXPORT_TIER", None)
            else:
                _os.environ["EGOANNOTATE_EXPORT_TIER"] = _prev_tier
            if _prev_snf is None:
                _os.environ.pop("EGOANNOTATE_STRICT_NO_FALLBACK", None)
            else:
                _os.environ["EGOANNOTATE_STRICT_NO_FALLBACK"] = _prev_snf
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "batch":
        store = JobQueueStore(args.db)
        mp4s = _discover_videos(args.input_dir, recursive=False)
        enqueued = [store.enqueue(v, args.out / v.stem, profile=args.profile) for v in mp4s]
        if args.enqueue_only:
            print(json.dumps({"enqueued": enqueued}, indent=2))
            return 0
        done = store.run_pending_batch(max_workers=args.workers)
        print(json.dumps({"processed": done}, indent=2))
        return 0

    if args.command == "batch-gpu":
        from src.egoannotate.cloud_io import download_cloud_uri_to_local, is_cloud_uri, sync_directory_to_cloud
        if is_cloud_uri(str(args.input_dir)):
            dl_info = download_cloud_uri_to_local(str(args.input_dir), args.out / "_cloud_ingest")
            args.input_dir = Path(dl_info["local_dir"])
        else:
            args.input_dir = Path(args.input_dir)
        import os as _os
        if args.consent_manifest is not None:
            _os.environ["EGOANNOTATE_CONSENT_MANIFEST"] = str(args.consent_manifest.resolve())
        mp4s = _discover_videos(args.input_dir, recursive=True)
        orch = MultiGPUBatchOrchestrator(
            out_root=args.out,
            profile=args.profile,
            max_gpus=args.max_gpus,
            stage_major=args.stage_major,
            export_tier=args.export_tier,
            preflight_media=True,
            max_clip_s=args.max_clip_s,
            strict_no_fallback=args.strict_no_fallback,
        )
        summary = orch.run_videos(mp4s)
        payload: dict[str, object] = {"episodes": summary}
        if args.shard_lerobot:
            ep_dirs = sorted(p.parent for p in args.out.glob("*/run_report.json"))
            if ep_dirs:
                payload["sharding"] = pack_sharded_lerobot_v3(
                    ep_dirs,
                    args.out / "lerobot_v3_sharded",
                    run_validation_gate=True,
                    ledger_path=orch.ledger.db_path,
                )
        print(json.dumps(payload, indent=2))
        if args.cloud_out:
            sync_directory_to_cloud(args.out, str(args.cloud_out), dry_run=False)
        failed_eps = [k for k, v in summary.items() if isinstance(v, dict) and "FAILED" in str(v.get("status", "")).upper()]
        if args.strict_no_fallback and failed_eps:
            return 1
        if mp4s and summary and len(failed_eps) >= len(summary):
            return 1
        return 0

    if args.command == "ray-batch":
        mp4s = _discover_videos(args.input_dir, recursive=True)
        ray_orch = RayStreamingOrchestrator(
            out_root=args.out,
            profile=args.profile,
            concurrency_per_stage=args.concurrency,
        )
        res = ray_orch.run_batch(mp4s, shard_lerobot=not args.no_shard)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "shard-lerobot":
        ep_dirs = sorted(p.parent for p in args.runs_dir.rglob("run_report.json"))
        shard_res = pack_sharded_lerobot_v3(
            ep_dirs,
            args.out,
            max_frames_per_shard=args.max_frames_per_shard,
            min_quality_score=args.min_quality,
            run_validation_gate=not args.skip_gate,
            ledger_path=args.ledger,
        )
        print(json.dumps(shard_res, indent=2))
        return 0

    if args.command == "validate-dataset":
        gate = validate_lerobot_v3_dataset(
            args.lerobot_dir,
            run_smoke_train=not args.no_smoke,
            smoke_epochs=args.epochs,
        )
        print(json.dumps(gate, indent=2))
        return 0 if gate["passed"] else 1

    if args.command == "worker":
        import uvicorn

        app = create_worker_app(args.db)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "export-qa":
        res = export_qa_artifacts(args.run_dir, render_overlay=not args.no_overlay)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "train-smoke":
        res = verify_policy_training(args.lerobot_dir, epochs=args.epochs)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "replay":
        xyz = tuple(float(v) for v in args.live_object_xyz) if args.live_object_xyz else None
        rpy = tuple(float(v) for v in args.live_object_rpy_deg) if args.live_object_rpy_deg else None
        res = validate_robot_replay(
            args.run_dir,
            embodiment=args.embodiment,
            control_hz=args.hz,
            live_object_xyz=xyz,  # type: ignore[arg-type]
            live_object_rpy_deg=rpy,  # type: ignore[arg-type]
            allow_uncalibrated_sim=args.allow_uncalibrated_sim,
            export_npz=args.export_npz,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["approved_for_execution"] else 1

    if args.command == "scaffold-gold":
        from src.egoannotate.gold_benchmark import scaffold_blind_gold_templates
        eps = sorted(p.parent for p in args.runs_dir.rglob("run_report.json"))
        print(json.dumps(scaffold_blind_gold_templates(eps, args.out_gold, args.out_csv, samples_per_episode=args.samples_per_episode), indent=2)); return 0
    if args.command == "benchmark-gold":
        from src.egoannotate.gold_benchmark import evaluate_episode_against_gold
        res = evaluate_episode_against_gold(args.episode_dir, args.gold); print(json.dumps(res, indent=2)); return 0 if res.get("calibrated") else 1
    if args.command == "sync-cloud":
        from src.egoannotate.cloud_io import sync_directory_to_cloud
        print(json.dumps(sync_directory_to_cloud(args.local_dir, args.dest, dry_run=args.dry_run), indent=2)); return 0
    if args.command == "export-groot-v2":
        from src.egoannotate.groot_bridge import export_groot_v2_bridge
        res = export_groot_v2_bridge(args.lerobot_v3_dir, args.out)
        print(json.dumps(res, indent=2)); return 0 if res["modality_validation"]["passed"] else 1
    if args.command == "onboard-urdf":
        from src.egoannotate.urdf_onboarding import onboard_custom_urdf
        res = onboard_custom_urdf(args.urdf_path, embodiment_name=args.name, out_yaml=args.out_yaml, table_z_m=args.table_z)
        print(json.dumps(res, indent=2)); return 0 if res["onboard_certified"] else 1
    if args.command == "v2a-benchmark":
        from src.egoannotate.v2a_groot_harness import run_v2a_benchmark
        rep = run_v2a_benchmark(args.lerobot_v3_dir, args.out, backend=args.backend, epochs=args.epochs, horizon=args.horizon)
        print(json.dumps(rep, indent=2))
        return 0 if rep.get("benchmark_passed") else 1
    if args.command == "audit-bundle":
        from src.egoannotate.audit_bundle import generate_audit_bundle
        cert = generate_audit_bundle(args.target_dir, gold_json=args.gold, labels_csv=args.labels_csv, commercial_strict=args.commercial_strict, run_smoke_train=args.smoke_train)
        print(json.dumps({"automated_audit_passed": cert["automated_audit_passed"], "hard_failures": cert["hard_failures"], "human_gold_calibration": cert["human_gold_calibration"]}, indent=2))
        return 0 if cert["automated_audit_passed"] else 1
    if args.command == "audit-licenses":
        for mod_name in _PLUGIN_MODULES:
            importlib.import_module(mod_name)
        print(json.dumps({"backends": REGISTRY.audit_table()}, indent=2))
        return 0

    if args.command == "doctor":
        import shutil
        import xml.etree.ElementTree as ET

        import torch

        from src.egoannotate.privacy_v3 import probe_nvenc_available

        for mod_name in _PLUGIN_MODULES:
            importlib.import_module(mod_name)
        ort_providers: list[str] = []
        try:
            import onnxruntime as ort
            ort_providers = list(ort.get_available_providers())
        except ImportError:
            pass
        urdf_checks: dict[str, dict[str, Any]] = {}
        for up in sorted(Path("configs/embodiments_v3/urdfs").glob("*.urdf")):
            root_el = ET.parse(up).getroot()
            links = root_el.findall("link")
            with_in = sum(1 for lk in links if lk.find("inertial") is not None)
            urdf_checks[up.name] = {"links": len(links), "links_with_inertial": with_in}
        ffmpeg_bin = shutil.which("ffmpeg")
        ffprobe_bin = shutil.which("ffprobe")
        cuda_ok = bool(torch.cuda.is_available())
        diag = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda_available": cuda_ok,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda_ok else [],
            "ort_providers": ort_providers,
            "ffmpeg": ffmpeg_bin,
            "ffprobe": ffprobe_bin,
            "h264_nvenc": bool(probe_nvenc_available(ffmpeg_bin)) if ffmpeg_bin else False,
            "optional_backends": {
                mod: (importlib.util.find_spec(mod) is not None)
                for mod in ("pybullet", "mujoco", "rtmlib", "moge", "sam2", "qwen_vl_utils", "rapidocr_onnxruntime", "lerobot")
            },
            "urdfs": urdf_checks,
            "commercial_backends_count": sum(1 for b in REGISTRY.audit_table() if b["commercial_ok"]),
            "healthy": bool(ffmpeg_bin and ffprobe_bin and importlib.util.find_spec("pybullet") is not None),
        }
        from src.egoannotate.video_io import probe_gpu_video_decoders
        diag["gpu_video_decoders"] = probe_gpu_video_decoders()
        print(json.dumps(diag, indent=2))
        return 0 if diag["healthy"] else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
