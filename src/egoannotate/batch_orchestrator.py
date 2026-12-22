"""Multi-GPU persistent batch orchestrator with 6-state ledger, live logs, and deadlock-proof DLQ."""

from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import queue
import sqlite3
import subprocess
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

LEDGER_STATES = (
    "PENDING",
    "PERCEPTION",
    "SEMANTICS",
    "RETARGETING",
    "VERIFIED",
    "SHARDED",
    "FAILED_DLQ",
)

_RECOVERABLE_WORKER_ERRORS = (
    RuntimeError,
    ValueError,
    OSError,
    KeyError,
    IndexError,
    TypeError,
    MemoryError,
    AssertionError,
    ArithmeticError,
    LookupError,
    NameError,
    AttributeError,
    ImportError,
    EOFError,
    subprocess.SubprocessError,
)



def assign_unique_episode_ids(
    video_paths: list[Path],
    manifest_ids: dict[Path, str] | None = None,
) -> dict[Path, str]:
    """Keep exact vp.stem when unique; disambiguate colliding nested filenames with _{hash8}."""
    stem_counts: dict[str, int] = {}
    for vp in video_paths:
        stem_counts[vp.stem] = stem_counts.get(vp.stem, 0) + 1
    out: dict[Path, str] = {}
    used: set[str] = set()
    for vp in video_paths:
        if stem_counts.get(vp.stem, 0) <= 1 and vp.stem not in used:
            ep_id = vp.stem
        else:
            mid = (manifest_ids or {}).get(vp)
            if mid:
                suffix = mid[:8]
            else:
                suffix = hashlib.sha256(str(vp.resolve()).encode("utf-8")).hexdigest()[:8]
            ep_id = f"{vp.stem}_{suffix}"
            n_dup = 1
            while ep_id in used:
                ep_id = f"{vp.stem}_{suffix}_{n_dup}"
                n_dup += 1
        used.add(ep_id)
        out[vp] = ep_id
    return out


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def compute_video_manifest_id(video_path: Path) -> str:
    """Compute deterministic sha256 manifest ID for a video file."""
    h = hashlib.sha256()
    with video_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_worker_devices(max_gpus: int | None = None) -> list[str]:
    """Return available CUDA device strings (cuda:0..N) or ['cpu']."""
    if not torch.cuda.is_available():
        return ["cpu"]
    count = int(torch.cuda.device_count())
    if max_gpus is not None:
        count = min(count, max(1, int(max_gpus)))
    return [f"cuda:{i}" for i in range(max(1, count))]


class BatchStateLedger:
    """WAL-mode SQLite 6-state checkpoint ledger for fault-tolerant large-scale batches."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS video_ledger (
                    manifest_id TEXT PRIMARY KEY,
                    episode_id TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    state TEXT NOT NULL,
                    gpu_device TEXT,
                    batch_scale REAL NOT NULL DEFAULT 1.0,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    quality_score REAL,
                    verdict TEXT,
                    wall_s REAL,
                    error_message TEXT,
                    updated_utc TEXT NOT NULL
                )
                """
            )

    def register_video(
        self,
        manifest_id: str,
        episode_id: str,
        video_path: Path,
        output_dir: Path,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO video_ledger (
                    manifest_id, episode_id, video_path, output_dir, state, updated_utc
                ) VALUES (?, ?, ?, ?, 'PENDING', ?)
                """,
                (manifest_id, episode_id, str(video_path), str(output_dir), now),
            )
            row = conn.execute(
                "SELECT * FROM video_ledger WHERE manifest_id = ?", (manifest_id,)
            ).fetchone()
        return dict(row) if row is not None else {}

    def transition(
        self,
        manifest_id: str,
        state: str,
        *,
        gpu_device: str | None = None,
        batch_scale: float | None = None,
        increment_attempts: bool = False,
        quality_score: float | None = None,
        verdict: str | None = None,
        wall_s: float | None = None,
        error_message: str | None = None,
    ) -> None:
        if state not in LEDGER_STATES:
            raise ValueError(f"Unsupported ledger state: {state}")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT attempts, batch_scale, gpu_device FROM video_ledger WHERE manifest_id = ?",
                (manifest_id,),
            ).fetchone()
            attempts = int(row["attempts"]) if row is not None else 0
            cur_scale = float(row["batch_scale"]) if row is not None else 1.0
            cur_dev = row["gpu_device"] if row is not None else None
            if increment_attempts:
                attempts += 1
            conn.execute(
                """
                UPDATE video_ledger
                SET state = ?, gpu_device = ?, batch_scale = ?, attempts = ?,
                    quality_score = COALESCE(?, quality_score),
                    verdict = COALESCE(?, verdict),
                    wall_s = COALESCE(?, wall_s),
                    error_message = ?,
                    updated_utc = ?
                WHERE manifest_id = ?
                """,
                (
                    state,
                    gpu_device if gpu_device is not None else cur_dev,
                    float(batch_scale) if batch_scale is not None else cur_scale,
                    attempts,
                    quality_score,
                    verdict,
                    wall_s,
                    error_message,
                    _utc_now(),
                    manifest_id,
                ),
            )

    def get(self, manifest_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM video_ledger WHERE manifest_id = ?", (manifest_id,)
            ).fetchone()
        return dict(row) if row is not None else None

    def list_all(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM video_ledger ORDER BY episode_id").fetchall()
        return [dict(r) for r in rows]


class DeadLetterQueue:
    """Append-only JSONL dead-letter queue for quarantined clips."""

    def __init__(self, dlq_path: Path) -> None:
        self.dlq_path = Path(dlq_path)
        self.dlq_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        manifest_id: str,
        episode_id: str,
        video_path: Path,
        error: str,
        trace_tail: str,
        batch_scale: float,
    ) -> None:
        entry = {
            "utc": _utc_now(),
            "manifest_id": manifest_id,
            "episode_id": episode_id,
            "video_path": str(video_path),
            "batch_scale": float(batch_scale),
            "error": str(error),
            "trace_tail": str(trace_tail)[-1200:],
        }
        line = json.dumps(entry) + "\n"
        with self.dlq_path.open("a", encoding="utf-8") as fh:
            try:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    fh.write(line)
                    fh.flush()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except ImportError:
                fh.write(line)
                fh.flush()


@dataclass(frozen=True)
class BatchWorkItem:
    manifest_id: str
    episode_id: str
    video_path: str
    output_dir: str


def _summarize_report(vp: Path, rep: dict[str, Any], wall_s: float) -> dict[str, Any]:
    gpu = rep.get("gpu_enrichment", {})
    return {
        "status": "OK",
        "file": vp.name,
        "frames": f"{rep['video']['processed_frames']}/{rep['video']['total_frames']}",
        "duration_s": rep["video"]["duration_s"],
        "hand_backend": rep.get("hand_backend_used"),
        "gloved_filled": rep.get("gloved_hand_dropouts_filled", 0),
        "quality_score": rep["quality"]["robot_readiness_score"],
        "verdict": rep["quality"]["verdict"],
        "flags": rep["quality"]["flags"],
        "privacy_pass": rep["privacy_audit"]["privacy_pass"],
        "faces_blurred": rep["privacy_audit"]["frames_blurred"],
        "unblurred_faces": rep["privacy_audit"]["verified_unblurred_faces"],
        "dino_detections": gpu.get("grounding_dino", {}).get("total_detections", 0),
        "depth_median": (gpu.get("metric_depth") or gpu.get("depth_anything_v2_small") or {}).get("median_depth_mean"),
        "vlm_captions": gpu.get("local_vlm", {}).get("sample_captions", [])[:4],
        "retargeting": {
            k: {"feas": v["overall_feasibility"], "fk_mm": v["mean_fk_pos_error_mm"]}
            for k, v in rep["retargeting"].items()
        },
        "wall_s": round(float(wall_s), 1),
    }


def _gpu_worker_loop(
    device_str: str,
    profile: str,
    ledger_path: str,
    dlq_path: str,
    work_source: Any,
    result_queue: Any,
    total_jobs: int | None = None,
) -> None:
    if device_str.startswith("cuda:"):
        gpu_index = device_str.split(":", 1)[1]
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_index
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import cv2
    import torch

    cv2.setNumThreads(2)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True

    from src.egoannotate.config import load_config
    from src.egoannotate.metric_sensors import discover_video_sensor_sidecars
    from src.egoannotate.pipeline_v3 import EgoAnnotateV3Pipeline

    ledger = BatchStateLedger(Path(ledger_path))
    dlq = DeadLetterQueue(Path(dlq_path))

    overrides: dict[str, Any] = {}
    if device_str == "cpu":
        overrides = {"runtime": {"device": "cpu"}}
    cfg = load_config(profile=profile, overrides=overrides)
    pipe = EgoAnnotateV3Pipeline(cfg=cfg)
    base_calib = cfg.geometry.calibration_yaml
    base_depth = cfg.geometry.metric_depth_path
    base_imu = cfg.geometry.imu_path
    base_tactile = cfg.tactile.external_tactile_path
    reported_ids: set[str] = set()

    is_queue = hasattr(work_source, "get")
    static_items: list[BatchWorkItem] = [] if is_queue else list(work_source)
    total_lbl = str(total_jobs) if total_jobs is not None else ("?" if is_queue else str(len(static_items)))
    print(
        f"[{device_str}] Worker online ({'dynamic work-stealing queue' if is_queue else f'{len(static_items)} video(s)'})",
        flush=True,
    )

    def _iter_items():
        if not is_queue:
            yield from static_items
            return
        while True:
            nxt = work_source.get()
            if nxt is None:
                break
            yield nxt

    try:
        for idx, item in enumerate(_iter_items(), start=1):
            vp = Path(item.video_path)
            ep_out = Path(item.output_dir)
            rep_file = ep_out / "run_report.json"

            existing = ledger.get(item.manifest_id)
            if (
                existing is not None
                and existing.get("state") in ("VERIFIED", "SHARDED")
                and rep_file.exists()
            ):
                rep = json.loads(rep_file.read_text(encoding="utf-8"))
                summary = _summarize_report(vp, rep, float(existing.get("wall_s") or 0.0))
                print(
                    f"[{device_str}] [{idx}/{total_lbl}] RESUMED {item.episode_id}",
                    flush=True,
                )
                result_queue.put((item.episode_id, summary))
                reported_ids.add(item.episode_id)
                continue

            completed = False
            last_exc = ""
            last_trace = ""
            for attempt_idx, batch_scale in enumerate((1.0, 0.5), start=1):
                os.environ["EGOANNOTATE_BATCH_SCALE"] = str(batch_scale)
                ledger.transition(
                    item.manifest_id,
                    "PERCEPTION",
                    gpu_device=device_str,
                    batch_scale=batch_scale,
                    increment_attempts=True,
                )
                print(
                    f"[{device_str}] [{idx}/{total_lbl}] START {item.episode_id} "
                    f"(attempt {attempt_idx}/2, batch_scale={batch_scale})",
                    flush=True,
                )
                t0 = time.time()
                try:
                    sidecars = discover_video_sensor_sidecars(vp)
                    pipe.cfg.geometry.calibration_yaml = sidecars["calibration_yaml"] or base_calib
                    pipe.cfg.geometry.metric_depth_path = sidecars["metric_depth_path"] or base_depth
                    pipe.cfg.geometry.imu_path = sidecars["imu_path"] or base_imu
                    pipe.cfg.tactile.external_tactile_path = sidecars["external_tactile_path"] or base_tactile
                    try:
                        pipe.run_video(vp, ep_out, episode_id=item.episode_id, use_cache=True)
                    finally:
                        pipe.cfg.geometry.calibration_yaml = base_calib
                        pipe.cfg.geometry.metric_depth_path = base_depth
                        pipe.cfg.geometry.imu_path = base_imu
                        pipe.cfg.tactile.external_tactile_path = base_tactile
                    wall_s = time.time() - t0
                    rep = json.loads(rep_file.read_text(encoding="utf-8"))
                    q_score = float(rep["quality"]["robot_readiness_score"])
                    verdict = str(rep["quality"]["verdict"])
                    ledger.transition(
                        item.manifest_id,
                        "VERIFIED",
                        gpu_device=device_str,
                        batch_scale=batch_scale,
                        quality_score=q_score,
                        verdict=verdict,
                        wall_s=wall_s,
                        error_message=None,
                    )
                    summary = _summarize_report(vp, rep, wall_s)
                    print(
                        f"[{device_str}] [{idx}/{total_lbl}] DONE  {item.episode_id} | "
                        f"score={q_score:.3f} ({verdict}) | hand={summary['hand_backend']} | "
                        f"wall={wall_s:.1f}s",
                        flush=True,
                    )
                    result_queue.put((item.episode_id, summary))
                    reported_ids.add(item.episode_id)
                    completed = True
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if idx % 25 == 0:
                        gc.collect()
                    break
                except _RECOVERABLE_WORKER_ERRORS as exc:
                    last_exc = f"{type(exc).__name__}: {exc}"
                    last_trace = traceback.format_exc()
                    print(
                        f"[{device_str}] [{idx}/{total_lbl}] ERROR {item.episode_id} "
                        f"(attempt {attempt_idx}/2): {last_exc}",
                        flush=True,
                    )
                    if "StrictNoFallbackViolation" in str(exc):
                        break
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if attempt_idx == 2:
                        ledger.transition(
                            item.manifest_id,
                            "FAILED_DLQ",
                            gpu_device=device_str,
                            batch_scale=batch_scale,
                            error_message=last_exc,
                        )
                        dlq.record(
                            manifest_id=item.manifest_id,
                            episode_id=item.episode_id,
                            video_path=vp,
                            error=last_exc,
                            trace_tail=last_trace,
                            batch_scale=batch_scale,
                        )
            if not completed:
                result_queue.put(
                    (
                        item.episode_id,
                        {
                            "status": "FAILED_DLQ",
                            "file": vp.name,
                            "error": last_exc,
                            "trace": last_trace[-600:],
                        },
                    )
                )
                reported_ids.add(item.episode_id)
    finally:
        for item in static_items:
            if item.episode_id not in reported_ids:
                result_queue.put(
                    (
                        item.episode_id,
                        {
                            "status": "FAILED_DLQ",
                            "file": Path(item.video_path).name,
                            "error": "Worker terminated before completing item",
                        },
                    )
                )


class MultiGPUBatchOrchestrator:
    """Distribute videos across all GPUs with persistent models, ledger, and deadlock-proof DLQ."""

    def __init__(
        self,
        out_root: Path,
        profile: str = "gpu_prod",
        max_gpus: int | None = None,
        stage_major: bool = False,
        export_tier: str = "full",
        preflight_media: bool | None = None,
        max_clip_s: float | None = None,
        strict_no_fallback: bool = False,
    ) -> None:
        self.out_root = Path(out_root)
        self.out_root.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.stage_major = bool(stage_major)
        self.export_tier = str(export_tier).strip().lower()
        self.preflight_media = bool(stage_major) if preflight_media is None else bool(preflight_media)
        self.max_clip_s = float(max_clip_s) if max_clip_s is not None and float(max_clip_s) > 0.0 else None
        self.strict_no_fallback = bool(strict_no_fallback)
        self.devices = detect_worker_devices(max_gpus=max_gpus)
        self.ledger = BatchStateLedger(self.out_root / "batch_ledger.sqlite3")
        self.dlq = DeadLetterQueue(self.out_root / "dlq.jsonl")
        self.summary_path = self.out_root / "batch_audit_summary.json"
        self.telemetry_path = self.out_root / "batch_telemetry.json"

    def run_videos(self, video_paths: list[Path]) -> dict[str, Any]:
        batch_t0 = time.perf_counter()
        prev_tier_env = os.environ.get("EGOANNOTATE_EXPORT_TIER")
        prev_sm_env = os.environ.get("EGOANNOTATE_STAGE_MAJOR_PIN_MODELS")
        prev_snf_env = os.environ.get("EGOANNOTATE_STRICT_NO_FALLBACK")
        if self.export_tier in ("minimal", "standard", "full"):
            os.environ["EGOANNOTATE_EXPORT_TIER"] = self.export_tier
        if self.stage_major:
            os.environ["EGOANNOTATE_STAGE_MAJOR_PIN_MODELS"] = "1"
        if self.strict_no_fallback:
            os.environ["EGOANNOTATE_STRICT_NO_FALLBACK"] = "1"
        from src.egoannotate.video_io import probe_video_ffprobe, split_long_video_lossless
        valid_paths: list[Path] = []
        total_video_dur_s = 0.0
        preflight_rejected: dict[str, Any] = {}
        for vp in video_paths:
            try:
                pr = probe_video_ffprobe(vp)
                total_video_dur_s += float(pr.get("duration_s", 0.0))
                if self.max_clip_s is not None and float(pr.get("duration_s", 0.0)) > self.max_clip_s * 1.05:
                    parts = split_long_video_lossless(vp, self.out_root / "_auto_split_clips", max_segment_s=self.max_clip_s)
                    valid_paths.extend(parts)
                else:
                    valid_paths.append(vp)
            except Exception as exc:  # noqa: BLE001
                if self.preflight_media:
                    preflight_rejected[vp.stem] = {"status": "FAILED_DLQ", "file": vp.name, "error": f"preflight_invalid_media:{exc}"}
                else:
                    valid_paths.append(vp)
        ordered = sorted(valid_paths, key=lambda p: p.stat().st_size, reverse=True)
        # 2-Phase Stage-Major: pre-warm video metadata/sha256 headers in parallel CPU threads before GPU workers spin up
        stage_major_prewarm_s = 0.0
        if self.stage_major and ordered:
            from concurrent.futures import ThreadPoolExecutor

            from src.egoannotate.video_io import compute_file_sha256

            t_pw = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(4, max(1, os.cpu_count() or 2))) as pw_pool:
                list(pw_pool.map(compute_file_sha256, ordered))
            stage_major_prewarm_s = round(time.perf_counter() - t_pw, 3)
        mids = {vp: compute_video_manifest_id(vp) for vp in ordered}
        ep_ids = assign_unique_episode_ids(ordered, manifest_ids=mids)
        work_items: list[BatchWorkItem] = []
        for vp in ordered:
            ep_id = ep_ids[vp]
            mid = mids[vp]
            ep_out = self.out_root / ep_id
            self.ledger.register_video(mid, ep_id, vp, ep_out)
            work_items.append(
                BatchWorkItem(
                    manifest_id=mid,
                    episode_id=ep_id,
                    video_path=str(vp),
                    output_dir=str(ep_out),
                )
            )

        buckets: list[list[BatchWorkItem]] = [[] for _ in self.devices]
        for idx, item in enumerate(work_items):
            buckets[idx % len(self.devices)].append(item)

        results: dict[str, Any] = {}
        if len(self.devices) == 1:
            local_q: list[tuple[str, dict[str, Any]]] = []

            class _LocalQueue:
                def put(self, val: tuple[str, dict[str, Any]]) -> None:
                    local_q.append(val)

            _gpu_worker_loop(
                self.devices[0],
                self.profile,
                str(self.ledger.db_path),
                str(self.dlq.dlq_path),
                buckets[0],
                _LocalQueue(),
            )
            for ep_id, summary in local_q:
                results[ep_id] = summary
        else:
            ctx = mp.get_context("spawn")
            work_q = ctx.Queue()
            result_q = ctx.Queue()
            active_devs = self.devices[: min(len(self.devices), max(1, len(work_items)))]
            for item in work_items:
                work_q.put(item)
            for _ in active_devs:
                work_q.put(None)
            procs = []
            for dev in active_devs:
                p = ctx.Process(
                    target=_gpu_worker_loop,
                    args=(
                        dev,
                        self.profile,
                        str(self.ledger.db_path),
                        str(self.dlq.dlq_path),
                        work_q,
                        result_q,
                        len(work_items),
                    ),
                )
                p.start()
                procs.append(p)

            expected = len(work_items)
            received = 0
            last_flush_t = time.monotonic()
            while received < expected:
                try:
                    ep_id, summary = result_q.get(timeout=5.0)
                    results[ep_id] = summary
                    received += 1
                    now_m = time.monotonic()
                    if received == expected or (received % 25 == 0) or (now_m - last_flush_t >= 5.0):
                        _atomic_write_json(self.summary_path, dict(sorted(results.items())))
                        last_flush_t = now_m
                except queue.Empty:
                    if not any(p.is_alive() for p in procs):
                        while True:
                            try:
                                ep_id, summary = result_q.get_nowait()
                                results[ep_id] = summary
                                received += 1
                            except queue.Empty:
                                break
                        break

            for p in procs:
                p.join(timeout=10.0)

            unreported_items = [item for item in work_items if item.episode_id not in results]
            for item in unreported_items:
                msg = "Worker process exited unexpectedly before reporting result"
                self.ledger.transition(item.manifest_id, "FAILED_DLQ", error_message=msg)
                self.dlq.record(
                    item.manifest_id,
                    item.episode_id,
                    Path(item.video_path),
                    msg,
                    msg,
                    batch_scale=0.5,
                )
                results[item.episode_id] = {
                    "status": "FAILED_DLQ",
                    "file": Path(item.video_path).name,
                    "error": msg,
                }

        results.update(preflight_rejected)
        if prev_tier_env is None:
            os.environ.pop("EGOANNOTATE_EXPORT_TIER", None)
        else:
            os.environ["EGOANNOTATE_EXPORT_TIER"] = prev_tier_env
        if prev_sm_env is None:
            os.environ.pop("EGOANNOTATE_STAGE_MAJOR_PIN_MODELS", None)
        else:
            os.environ["EGOANNOTATE_STAGE_MAJOR_PIN_MODELS"] = prev_sm_env
        if prev_snf_env is None:
            os.environ.pop("EGOANNOTATE_STRICT_NO_FALLBACK", None)
        else:
            os.environ["EGOANNOTATE_STRICT_NO_FALLBACK"] = prev_snf_env
        wall_s = max(time.perf_counter() - batch_t0, 1e-4)
        gpu_n = max(1, len(self.devices))
        vid_hrs = total_video_dur_s / 3600.0
        gpu_hrs = (wall_s * gpu_n) / 3600.0
        status_counts: dict[str, int] = {}
        for rec in results.values():
            st = str(rec.get("status", "UNKNOWN"))
            status_counts[st] = status_counts.get(st, 0) + 1
        telemetry = {
            "schema": "egoannotate_batch_telemetry_v1",
            "profile": self.profile,
            "stage_major": self.stage_major,
            "stage_major_prewarm_s": stage_major_prewarm_s,
            "strict_no_fallback": self.strict_no_fallback,
            "export_tier": self.export_tier,
            "devices": list(self.devices),
            "videos_submitted": len(video_paths),
            "preflight_rejected": len(preflight_rejected),
            "status_counts": status_counts,
            "total_video_duration_s": round(total_video_dur_s, 3),
            "batch_wall_s": round(wall_s, 3),
            "gpu_hours_per_video_hour": round(gpu_hrs / max(vid_hrs, 1e-6), 4) if vid_hrs > 0 else None,
            "video_hours_per_gpu_hour": round(vid_hrs / max(gpu_hrs, 1e-6), 4) if gpu_hrs > 0 else None,
        }
        _atomic_write_json(self.telemetry_path, telemetry)
        ordered_results = dict(sorted(results.items()))
        _atomic_write_json(self.summary_path, ordered_results)
        return ordered_results
