"""Atomic multi-episode sharded LeRobotDataset v3.0 packer (Parquet + MP4 shards + offset tables)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.egoannotate.batch_orchestrator import BatchStateLedger
from src.egoannotate.exporters_v3 import _array_stats
from src.egoannotate.policy_gate import validate_lerobot_v3_dataset


def _concat_mp4_files(mp4_paths: list[Path], dst_mp4: Path, target_fps: float | None = None) -> None:
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if len(mp4_paths) == 1 and target_fps is None:
        shutil.copy2(mp4_paths[0], dst_mp4)
        return
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required to concatenate LeRobot v3.0 video shards.")
    import tempfile
    with tempfile.TemporaryDirectory(prefix="ego_shard_mux_") as td:
        td_p = Path(td)
        combined_h264 = td_p / "shard.h264"
        with combined_h264.open("wb") as out_bs:
            for idx_p, mp in enumerate(mp4_paths):
                seg_bs = td_p / f"p_{idx_p:04d}.h264"
                r_bs = subprocess.run(
                    [
                        ffmpeg, "-y", "-loglevel", "error", "-i", str(mp.resolve()),
                        "-c:v", "copy", "-bsf:v", "h264_mp4toannexb", "-f", "h264", str(seg_bs),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if r_bs.returncode != 0:
                    raise RuntimeError(f"ffmpeg shard Annex-B extract failed on {mp.name}: {r_bs.stderr.strip()}")
                with seg_bs.open("rb") as in_bs:
                    shutil.copyfileobj(in_bs, out_bs, length=1 << 20)
                seg_bs.unlink(missing_ok=True)
        mux_fps = float(target_fps) if (target_fps is not None and target_fps > 0) else 30.0
        res = subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-fflags", "+genpts", "-r", f"{mux_fps:.6f}", "-f", "h264", "-i", str(combined_h264),
                "-c:v", "copy", "-video_track_timescale", "90000",
                "-movflags", "+faststart", "-an", str(dst_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg shard CFR remux failed: {res.stderr.strip()}")



def _letterbox_mp4_to_resolution(
    src_mp4: Path,
    dst_mp4: Path,
    width: int,
    height: int,
    target_fps: float,
) -> None:
    from src.egoannotate.privacy_v3 import probe_nvenc_available

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary required for resolution standardization.")
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
    )
    use_nvenc = probe_nvenc_available(ffmpeg)
    enc_args = (
        ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "22"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "superfast", "-crf", "22"]
    )
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src_mp4.resolve()),
        "-vf", vf, "-vsync", "passthrough",
        *enc_args, "-bf", "0", "-g", "15", "-pix_fmt", "yuv420p",
        "-video_track_timescale", "90000", "-an", str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg letterbox failed on {src_mp4.name}: {res.stderr[-400:]}")


class _StreamingArrayStats:
    """Exact float64 Chan/Welford parallel accumulator + bounded-RAM reservoir quantiles (q01/q99)."""

    def __init__(self, max_reservoir: int = 8192) -> None:
        self.count: int = 0
        self.vmin: np.ndarray | None = None
        self.vmax: np.ndarray | None = None
        self.mean: np.ndarray | None = None
        self.m2: np.ndarray | None = None
        self._max_buf: int = max(256, int(max_reservoir))
        self._sample_buf: np.ndarray | None = None
        self._rng = np.random.default_rng(42)

    def update(self, arr: np.ndarray) -> None:
        if arr.size == 0:
            return
        f = np.asarray(arr, dtype=np.float64)
        if f.ndim == 1:
            f = f[:, None]
        n_b = int(f.shape[0])
        if n_b == 0:
            return
        sub = f if n_b <= 1024 else f[np.linspace(0, n_b - 1, 1024, dtype=int)]
        prev_buf = self._sample_buf
        if prev_buf is None:
            next_buf = sub[: self._max_buf].copy()
        else:
            merged = np.concatenate([prev_buf, sub], axis=0)
            if merged.shape[0] > self._max_buf:
                keep = self._rng.choice(merged.shape[0], size=self._max_buf, replace=False)
                next_buf = merged[keep]
            else:
                next_buf = merged
        self._sample_buf = next_buf
        b_min = np.min(f, axis=0)
        b_max = np.max(f, axis=0)
        b_mean = np.mean(f, axis=0)
        b_m2 = np.sum((f - b_mean) ** 2, axis=0)
        if self.count == 0 or self.mean is None or self.m2 is None or self.vmin is None or self.vmax is None:
            self.count = n_b
            self.vmin = b_min
            self.vmax = b_max
            self.mean = b_mean
            self.m2 = b_m2
            return
        n_a = self.count
        n_tot = n_a + n_b
        delta = b_mean - self.mean
        self.mean = self.mean + delta * (float(n_b) / float(n_tot))
        self.m2 = self.m2 + b_m2 + (delta ** 2) * (float(n_a) * float(n_b) / float(n_tot))
        self.vmin = np.minimum(self.vmin, b_min)
        self.vmax = np.maximum(self.vmax, b_max)
        self.count = n_tot

    def to_dict(self) -> dict[str, Any]:
        if self.count == 0 or self.mean is None or self.m2 is None or self.vmin is None or self.vmax is None:
            return {"min": [], "max": [], "mean": [], "std": [], "q01": [], "q99": [], "count": [0]}
        std = np.sqrt(np.maximum(self.m2 / float(self.count), 0.0))
        buf = self._sample_buf
        q01 = np.percentile(buf, 1, axis=0) if (buf is not None and len(buf) > 0) else self.vmin
        q99 = np.percentile(buf, 99, axis=0) if (buf is not None and len(buf) > 0) else self.vmax
        return {
            "min": [round(float(v), 6) for v in self.vmin],
            "max": [round(float(v), 6) for v in self.vmax],
            "mean": [round(float(v), 6) for v in self.mean],
            "std": [round(float(v), 6) for v in std],
            "q01": [round(float(v), 6) for v in q01],
            "q99": [round(float(v), 6) for v in q99],
            "count": [int(self.count)],
        }


def _arrow_col_to_numpy(col: pa.ChunkedArray | pa.Array, dtype: Any) -> np.ndarray:
    """Zero-copy Arrow->NumPy conversion for uniform list/scalar columns with safe fallback."""
    arr_pa = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n = len(arr_pa)
    if n == 0:
        return np.empty((0,), dtype=dtype)
    if pa.types.is_list(arr_pa.type) or pa.types.is_large_list(arr_pa.type):
        try:
            offs = arr_pa.offsets.to_numpy(zero_copy_only=False)
            if offs.size == n + 1 and int(offs[0]) == 0:
                widths = np.diff(offs)
                if widths.size > 0 and int(widths[0]) > 0 and bool(np.all(widths == widths[0])):
                    vals = arr_pa.values.to_numpy(zero_copy_only=False)
                    if int(offs[-1]) == len(vals):
                        return np.asarray(vals.reshape(n, int(widths[0])), dtype=dtype)
        except (ValueError, TypeError, pa.ArrowInvalid):
            pass
    elif not pa.types.is_nested(arr_pa.type):
        try:
            return np.asarray(arr_pa.to_numpy(zero_copy_only=False), dtype=dtype)
        except (ValueError, TypeError, pa.ArrowInvalid):
            pass
    return np.asarray(arr_pa.to_pylist(), dtype=dtype)


def pack_sharded_lerobot_v3(
    episode_dirs: list[Path],
    output_dir: Path,
    *,
    max_frames_per_shard: int = 50000,
    min_quality_score: float = 0.0,
    run_validation_gate: bool = True,
    ledger_path: Path | None = None,
    chunks_size: int = 1000,
) -> dict[str, Any]:
    """Atomically pack QA-verified episode runs into a multi-episode sharded LeRobot v3.0 dataset."""
    out_final = Path(output_dir)
    staging = out_final.parent / f".{out_final.name}.staging_{uuid.uuid4().hex[:8]}"
    data_dir = staging / "data" / "chunk-000"
    vid_dir = staging / "videos" / "observation.images.ego" / "chunk-000"
    meta_dir = staging / "meta"
    ep_meta_dir = meta_dir / "episodes" / "chunk-000"
    for d in (data_dir, vid_dir, meta_dir, ep_meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    global_tasks: dict[str, int] = {}
    global_subtasks: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    accepted_manifests: list[str] = []

    shard_idx = 0
    shard_tables: list[pa.Table] = []
    shard_videos: list[Path] = []
    extra_cam_keys: list[str] = []
    dropped_extra_cam_keys: set[str] = set()
    shard_extra_videos: dict[str, list[Path]] = {}
    shard_frames = 0
    shard_video_cursor_s = 0.0
    shard_video_spec: tuple[int, int, int] | None = None
    global_frame_cursor = 0
    base_info: dict[str, Any] | None = None
    dataset_fps: float = 30.0
    _res_set: set[tuple[int, int]] = set()
    _eligible_mp4s: list[Path] = []
    _ref_fps: float | None = None
    for _ep_d in sorted(episode_dirs):
        _rp = _ep_d / "run_report.json"
        _lr = _ep_d / "lerobot_v3"
        _pq = _lr / "data" / "chunk-000" / "file-000.parquet"
        _mp4 = _lr / "videos" / "observation.images.ego" / "chunk-000" / "file-000.mp4"
        _inf = _lr / "meta" / "info.json"
        if not (_rp.exists() and _pq.exists() and _mp4.exists() and _inf.exists()):
            continue
        try:
            _r = json.loads(_rp.read_text(encoding="utf-8"))
            _inf_d = json.loads(_inf.read_text(encoding="utf-8"))
            _priv = _r.get("privacy_audit", {})
            _qs = float(_r.get("quality", {}).get("robot_readiness_score", 0.0))
            _vd = str(_r.get("quality", {}).get("verdict", "QUARANTINE"))
            if not _priv.get("privacy_pass", False) or int(_priv.get("verified_unblurred_faces", 0)) > 0:
                continue
            if _vd == "QUARANTINE" or _qs < float(min_quality_score):
                continue
            _efps = float(_inf_d.get("fps") or _r.get("video", {}).get("processing_fps") or 30.0)
            if _ref_fps is None:
                _ref_fps = _efps
            elif abs(_efps - _ref_fps) / max(_ref_fps, 1e-6) > 0.02:
                continue
            _w = int(_r.get("video", {}).get("width", 0))
            _h = int(_r.get("video", {}).get("height", 0))
            if _w > 0 and _h > 0:
                _res_set.add((_w, _h))
                _eligible_mp4s.append(_mp4)
        except (OSError, ValueError, KeyError):
            pass
    canonical_wh: tuple[int, int] | None = None
    if len(_res_set) > 1:
        med_ar = float(np.median([float(rw) / max(float(rh), 1.0) for rw, rh in _res_set]))
        canonical_wh = (1280, 720) if med_ar >= 1.0 else (720, 1280)
    norm_vid_dir = staging / "_norm_videos"
    pre_norm_map: dict[Path, Path] = {}
    if canonical_wh is not None:
        from src.egoannotate.privacy_v3 import probe_nvenc_available

        norm_vid_dir.mkdir(parents=True, exist_ok=True)
        norm_jobs: list[tuple[Path, Path]] = []
        for idx_n, _mp4 in enumerate(_eligible_mp4s):
            dst_n = norm_vid_dir / f"ep_{idx_n:05d}.mp4"
            norm_jobs.append((_mp4, dst_n))
            pre_norm_map[_mp4] = dst_n
        lb_fps = float(_ref_fps) if (_ref_fps and _ref_fps > 0) else 30.0
        max_lb = 2 if probe_nvenc_available() else min(4, max(1, os.cpu_count() or 2))
        if len(norm_jobs) > 1 and max_lb > 1:
            cw, ch = canonical_wh
            with ThreadPoolExecutor(max_workers=max_lb) as lb_pool:
                list(lb_pool.map(lambda pair: _letterbox_mp4_to_resolution(pair[0], pair[1], cw, ch, lb_fps), norm_jobs))
        else:
            cw, ch = canonical_wh
            for src_n, dst_n in norm_jobs:
                _letterbox_mp4_to_resolution(src_n, dst_n, cw, ch, lb_fps)

    chunks_size_eff = max(1, int(chunks_size))
    stats_acc: dict[str, _StreamingArrayStats] = {
        "observation.state": _StreamingArrayStats(),
        "observation.state_ego_gravity": _StreamingArrayStats(),
        "action": _StreamingArrayStats(),
        "action.canonical_delta": _StreamingArrayStats(),
        "action.chunk_relative_se3": _StreamingArrayStats(),
        "observation.tactile": _StreamingArrayStats(),
        "observation.camera_pose_world": _StreamingArrayStats(),
    }
    per_episode_stats: list[dict[str, Any]] = []

    def _flush_shard() -> None:
        nonlocal shard_idx, shard_tables, shard_videos, shard_extra_videos, shard_frames, shard_video_cursor_s, shard_video_spec
        if not shard_tables:
            return
        c_idx, f_idx = divmod(shard_idx, chunks_size_eff)
        s_data_dir = staging / "data" / f"chunk-{c_idx:03d}"
        s_vid_dir = staging / "videos" / "observation.images.ego" / f"chunk-{c_idx:03d}"
        s_data_dir.mkdir(parents=True, exist_ok=True)
        s_vid_dir.mkdir(parents=True, exist_ok=True)
        combined = pa.concat_tables(shard_tables, promote_options="default")
        pq.write_table(combined, s_data_dir / f"file-{f_idx:03d}.parquet", compression="zstd")
        _concat_mp4_files(shard_videos, s_vid_dir / f"file-{f_idx:03d}.mp4", target_fps=dataset_fps)
        for ex_vk in list(extra_cam_keys):
            ex_list = shard_extra_videos.get(ex_vk) or []
            if len(ex_list) == len(shard_videos):
                ex_dir = staging / "videos" / ex_vk / f"chunk-{c_idx:03d}"
                ex_dir.mkdir(parents=True, exist_ok=True)
                _concat_mp4_files(ex_list, ex_dir / f"file-{f_idx:03d}.mp4", target_fps=dataset_fps)
            else:
                dropped_extra_cam_keys.add(ex_vk)
        shard_extra_videos = {k: [] for k in extra_cam_keys}
        shard_idx += 1
        shard_tables = []
        shard_videos = []
        shard_frames = 0
        shard_video_cursor_s = 0.0
        shard_video_spec = None

    try:
        for ep_dir in sorted(episode_dirs):
            rep_path = ep_dir / "run_report.json"
            lr_dir = ep_dir / "lerobot_v3"
            pq_src = lr_dir / "data" / "chunk-000" / "file-000.parquet"
            mp4_src = lr_dir / "videos" / "observation.images.ego" / "chunk-000" / "file-000.mp4"
            info_src = lr_dir / "meta" / "info.json"
            if not (rep_path.exists() and pq_src.exists() and mp4_src.exists() and info_src.exists()):
                skipped.append({"dir": str(ep_dir), "reason": "incomplete_episode_artifacts"})
                continue

            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            q_score = float(rep.get("quality", {}).get("robot_readiness_score", 0.0))
            verdict = str(rep.get("quality", {}).get("verdict", "QUARANTINE"))
            priv = rep.get("privacy_audit", {})
            if not priv.get("privacy_pass", False) or int(priv.get("verified_unblurred_faces", 0)) > 0:
                skipped.append({"dir": str(ep_dir), "reason": "privacy_gate_failed"})
                continue
            if verdict == "QUARANTINE" or q_score < float(min_quality_score):
                skipped.append({"dir": str(ep_dir), "reason": f"quality_gate_failed:{verdict}:{q_score}"})
                continue

            ep_info = json.loads(info_src.read_text(encoding="utf-8"))
            ep_fps = float(ep_info.get("fps") or rep.get("video", {}).get("processing_fps") or 30.0)
            if base_info is None:
                base_info = ep_info
                dataset_fps = ep_fps
                extra_cam_keys = sorted(
                    fk for fk, fmeta in (ep_info.get("features") or {}).items()
                    if fk != "observation.images.ego" and isinstance(fmeta, dict) and fmeta.get("dtype") == "video"
                )
                shard_extra_videos = {k: [] for k in extra_cam_keys}
            elif abs(ep_fps - dataset_fps) / max(dataset_fps, 1e-6) > 0.02:
                skipped.append(
                    {
                        "dir": str(ep_dir),
                        "reason": f"fps_mismatch_with_dataset_fps:{ep_fps:.4f}_vs_{dataset_fps:.4f}",
                    }
                )
                continue
            tbl = pq.read_table(pq_src)
            ep_len = tbl.num_rows
            if ep_len == 0:
                skipped.append({"dir": str(ep_dir), "reason": "empty_episode"})
                continue

            cur_spec = (
                int(canonical_wh[0]) if canonical_wh is not None else int(rep.get("video", {}).get("width", 0)),
                int(canonical_wh[1]) if canonical_wh is not None else int(rep.get("video", {}).get("height", 0)),
                round(float(rep.get("video", {}).get("processing_fps", 30.0))),
            )
            if shard_frames > 0 and (
                (shard_frames + ep_len) > max_frames_per_shard
                or (shard_video_spec is not None and cur_spec != shard_video_spec)
            ):
                _flush_shard()
            if shard_video_spec is None:
                shard_video_spec = cur_spec

            ep_idx = len(episode_rows)
            tasks_pq_src = lr_dir / "meta" / "tasks.parquet"
            local_task_map: dict[int, str] = {}
            if tasks_pq_src.exists():
                tt = pq.read_table(tasks_pq_src)
                for tid, ttxt in zip(tt["task_index"].to_pylist(), tt["task"].to_pylist()):
                    local_task_map[int(tid)] = str(ttxt)

            remapped_tids: list[int] = []
            for old_tid in tbl["task_index"].to_pylist():
                t_str = local_task_map.get(int(old_tid), str(rep.get("language", {}).get("task_goal", "manipulate")))
                if t_str not in global_tasks:
                    global_tasks[t_str] = len(global_tasks)
                remapped_tids.append(global_tasks[t_str])

            subtasks_pq_src = lr_dir / "meta" / "subtasks.parquet"
            subtask_offset = len(global_subtasks)
            if subtasks_pq_src.exists():
                stt = pq.read_table(subtasks_pq_src)
                for row_i in range(stt.num_rows):
                    global_subtasks.append(
                        {
                            "subtask_index": len(global_subtasks),
                            "episode_index": ep_idx,
                            "subtask": str(stt["subtask"][row_i].as_py()),
                            "start_frame": int(stt["start_frame"][row_i].as_py()),
                            "end_frame": int(stt["end_frame"][row_i].as_py()),
                            "start_s": float(stt["start_s"][row_i].as_py()),
                            "end_s": float(stt["end_s"][row_i].as_py()),
                        }
                    )

            new_cols: dict[str, Any] = {}
            for cname in tbl.column_names:
                if cname == "episode_index":
                    new_cols[cname] = pa.array(np.full(ep_len, ep_idx, dtype=np.int64), type=pa.int64())
                elif cname == "index":
                    new_cols[cname] = pa.array(
                        np.arange(global_frame_cursor, global_frame_cursor + ep_len, dtype=np.int64),
                        type=pa.int64(),
                    )
                elif cname == "task_index":
                    new_cols[cname] = pa.array(remapped_tids, type=pa.int64())
                elif cname == "subtask_index":
                    orig_st = _arrow_col_to_numpy(tbl[cname], np.int64)
                    new_cols[cname] = pa.array(orig_st + subtask_offset, type=pa.int64())
                elif cname == "timestamp":
                    new_cols[cname] = pa.array(
                        np.arange(ep_len, dtype=np.float64) / max(dataset_fps, 1e-6),
                        type=pa.float64(),
                    )
                else:
                    new_cols[cname] = tbl[cname]

            ep_stat_entry: dict[str, Any] = {"episode_index": ep_idx, "episode_id": rep["episode_id"]}
            for cname_s in tbl.column_names:
                if cname_s.startswith("retargeted.") and cname_s not in stats_acc:
                    stats_acc[cname_s] = _StreamingArrayStats()
            for skey, acc_obj in stats_acc.items():
                if skey in tbl.column_names:
                    arr = _arrow_col_to_numpy(tbl[skey], np.float32)
                    acc_obj.update(arr)
                    ep_stat_entry[skey] = _array_stats(arr)
            per_episode_stats.append(ep_stat_entry)

            fps_ep = dataset_fps
            dur_s = float(ep_len) / max(fps_ep, 1e-6)
            ep_goal = str(rep.get("language", {}).get("task_goal", "Manipulate object"))
            if ep_goal not in global_tasks:
                global_tasks[ep_goal] = len(global_tasks)

            cur_chunk_idx, cur_file_idx = divmod(shard_idx, chunks_size_eff)
            episode_rows.append(
                {
                    "episode_index": ep_idx,
                    "episode_id": str(rep["episode_id"]),
                    "tasks": [ep_goal],
                    "length": ep_len,
                    "data/chunk_index": cur_chunk_idx,
                    "data/file_index": cur_file_idx,
                    "dataset_from_index": global_frame_cursor,
                    "dataset_to_index": global_frame_cursor + ep_len,
                    "videos/observation.images.ego/chunk_index": cur_chunk_idx,
                    "videos/observation.images.ego/file_index": cur_file_idx,
                    "videos/observation.images.ego/from_timestamp": round(shard_video_cursor_s, 6),
                    "videos/observation.images.ego/to_timestamp": round(shard_video_cursor_s + dur_s, 6),
                    "robot_readiness_score": q_score,
                    "quality_verdict": verdict,
                    "sim_replay_ready": bool(rep.get("robot_replay", {}).get("sim_replay_ready", False)),
                    "vla_training_ready": bool(rep.get("robot_replay", {}).get("vla_training_ready", False)),
                    "privacy_pass": bool(priv.get("privacy_pass", False)),
                    "verified_unblurred_faces": int(priv.get("verified_unblurred_faces", 0)),
                    "frames_blurred": int(priv.get("frames_blurred", 0)),
                    "any_hand_valid_ratio": float(
                        rep.get("hand_stats", {}).get(
                            "any_hand_valid_ratio",
                            rep.get("quality", {}).get("dimensions", {}).get("hand_visibility", 0.0),
                        )
                    ),
                    "consent_status": str(rep.get("consent_audit", {}).get("status", "unconfigured_external_required")),
                    "environment_tag": str(rep.get("language", {}).get("environment_tag", "general_workspace")),
                    "domain_taxonomy": str(rep.get("language", {}).get("domain_taxonomy", "general_manipulation")),
                    "depth_provenance": str(rep.get("depth_provenance", "estimated_metric_monocular")),
                }
            )
            vid_sha = str(rep.get("video", {}).get("video_sha256", ""))
            if vid_sha:
                accepted_manifests.append(vid_sha)

            shard_tables.append(pa.table(new_cols))
            for ex_vk in extra_cam_keys:
                ex_src = lr_dir / "videos" / ex_vk / "chunk-000" / "file-000.mp4"
                if ex_src.exists():
                    shard_extra_videos.setdefault(ex_vk, []).append(ex_src)
            if canonical_wh is not None:
                norm_mp4 = pre_norm_map.get(mp4_src)
                if norm_mp4 is None or not norm_mp4.exists():
                    norm_mp4 = norm_vid_dir / f"ep_{ep_idx:05d}.mp4"
                    _letterbox_mp4_to_resolution(mp4_src, norm_mp4, canonical_wh[0], canonical_wh[1], dataset_fps)
                shard_videos.append(norm_mp4)
            else:
                shard_videos.append(mp4_src)
            shard_frames += ep_len
            shard_video_cursor_s += dur_s
            global_frame_cursor += ep_len

        _flush_shard()
        if canonical_wh is not None:
            shutil.rmtree(norm_vid_dir, ignore_errors=True)

        if not episode_rows or base_info is None:
            raise RuntimeError(f"No valid episodes passed QA/privacy gates to shard (skipped={len(skipped)}).")

        tasks_sorted = sorted(global_tasks.items(), key=lambda kv: kv[1])
        pq.write_table(
            pa.table(
                {
                    "task_index": pa.array([idx for _, idx in tasks_sorted], type=pa.int64()),
                    "task": pa.array([txt for txt, _ in tasks_sorted], type=pa.string()),
                }
            ),
            meta_dir / "tasks.parquet",
        )
        (meta_dir / "tasks.jsonl").unlink(missing_ok=True)

        if not global_subtasks:
            global_subtasks.append(
                {
                    "subtask_index": 0,
                    "episode_index": 0,
                    "subtask": tasks_sorted[0][0],
                    "start_frame": 0,
                    "end_frame": max(0, global_frame_cursor - 1),
                    "start_s": 0.0,
                    "end_s": float(episode_rows[0]["videos/observation.images.ego/to_timestamp"]),
                }
            )
        pq.write_table(
            pa.table(
                {
                    "subtask_index": pa.array([r["subtask_index"] for r in global_subtasks], type=pa.int64()),
                    "episode_index": pa.array([r["episode_index"] for r in global_subtasks], type=pa.int64()),
                    "subtask": pa.array([r["subtask"] for r in global_subtasks], type=pa.string()),
                    "start_frame": pa.array([r["start_frame"] for r in global_subtasks], type=pa.int64()),
                    "end_frame": pa.array([r["end_frame"] for r in global_subtasks], type=pa.int64()),
                    "start_s": pa.array([r["start_s"] for r in global_subtasks], type=pa.float64()),
                    "end_s": pa.array([r["end_s"] for r in global_subtasks], type=pa.float64()),
                }
            ),
            meta_dir / "subtasks.parquet",
        )

        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([r["episode_index"] for r in episode_rows], type=pa.int64()),
                    "episode_id": pa.array([r["episode_id"] for r in episode_rows], type=pa.string()),
                    "tasks": pa.array([r["tasks"] for r in episode_rows], type=pa.list_(pa.string())),
                    "length": pa.array([r["length"] for r in episode_rows], type=pa.int64()),
                    "data/chunk_index": pa.array([r["data/chunk_index"] for r in episode_rows], type=pa.int64()),
                    "data/file_index": pa.array([r["data/file_index"] for r in episode_rows], type=pa.int64()),
                    "dataset_from_index": pa.array(
                        [r["dataset_from_index"] for r in episode_rows], type=pa.int64()
                    ),
                    "dataset_to_index": pa.array(
                        [r["dataset_to_index"] for r in episode_rows], type=pa.int64()
                    ),
                    "videos/observation.images.ego/chunk_index": pa.array(
                        [r["videos/observation.images.ego/chunk_index"] for r in episode_rows], type=pa.int64()
                    ),
                    "videos/observation.images.ego/file_index": pa.array(
                        [r["videos/observation.images.ego/file_index"] for r in episode_rows], type=pa.int64()
                    ),
                    "videos/observation.images.ego/from_timestamp": pa.array(
                        [r["videos/observation.images.ego/from_timestamp"] for r in episode_rows],
                        type=pa.float64(),
                    ),
                    "videos/observation.images.ego/to_timestamp": pa.array(
                        [r["videos/observation.images.ego/to_timestamp"] for r in episode_rows],
                        type=pa.float64(),
                    ),
                    **{
                        k_col: v_arr
                        for ex_vk in [k for k in extra_cam_keys if k not in dropped_extra_cam_keys]
                        for k_col, v_arr in (
                            (f"videos/{ex_vk}/chunk_index", pa.array([r["videos/observation.images.ego/chunk_index"] for r in episode_rows], type=pa.int64())),
                            (f"videos/{ex_vk}/file_index", pa.array([r["videos/observation.images.ego/file_index"] for r in episode_rows], type=pa.int64())),
                            (f"videos/{ex_vk}/from_timestamp", pa.array([r["videos/observation.images.ego/from_timestamp"] for r in episode_rows], type=pa.float64())),
                            (f"videos/{ex_vk}/to_timestamp", pa.array([r["videos/observation.images.ego/to_timestamp"] for r in episode_rows], type=pa.float64())),
                        )
                    },
                    "robot_readiness_score": pa.array(
                        [r["robot_readiness_score"] for r in episode_rows], type=pa.float32()
                    ),
                    "quality_verdict": pa.array([r["quality_verdict"] for r in episode_rows], type=pa.string()),
                    "sim_replay_ready": pa.array([r["sim_replay_ready"] for r in episode_rows], type=pa.bool_()),
                    "vla_training_ready": pa.array([r["vla_training_ready"] for r in episode_rows], type=pa.bool_()),
                    "privacy_pass": pa.array([r["privacy_pass"] for r in episode_rows], type=pa.bool_()),
                    "verified_unblurred_faces": pa.array(
                        [r["verified_unblurred_faces"] for r in episode_rows], type=pa.int64()
                    ),
                    "any_hand_valid_ratio": pa.array(
                        [r["any_hand_valid_ratio"] for r in episode_rows], type=pa.float32()
                    ),
                    "consent_status": pa.array([r["consent_status"] for r in episode_rows], type=pa.string()),
                    "environment_tag": pa.array([r["environment_tag"] for r in episode_rows], type=pa.string()),
                    "domain_taxonomy": pa.array([r["domain_taxonomy"] for r in episode_rows], type=pa.string()),
                    "depth_provenance": pa.array(
                        [r["depth_provenance"] for r in episode_rows], type=pa.string()
                    ),
                }
            ),
            ep_meta_dir / "file-000.parquet",
        )
        (meta_dir / "episodes.jsonl").unlink(missing_ok=True)

        total_chunks_eff = max(1, (shard_idx + chunks_size_eff - 1) // chunks_size_eff)
        norm_meta = {
            "mode": "aspect_preserving_letterbox" if canonical_wh is not None else "native_uniform",
            "source_resolutions_wh": [[int(rw), int(rh)] for rw, rh in sorted(_res_set)],
            "target_resolution_wh": (
                [int(canonical_wh[0]), int(canonical_wh[1])]
                if canonical_wh is not None
                else (next([int(rw), int(rh)] for rw, rh in sorted(_res_set)) if _res_set else None)
            ),
            "cropped": False,
            "distorted": False,
        }
        info_out = json.loads(json.dumps(base_info))
        info_out.update(
            {
                "codebase_version": "v3.0",
                "fps": dataset_fps,
                "chunks_size": chunks_size_eff,
                "total_chunks": total_chunks_eff,
                "total_episodes": len(episode_rows),
                "total_frames": global_frame_cursor,
                "total_tasks": len(tasks_sorted),
                "total_subtasks": len(global_subtasks),
                "total_shards": shard_idx,
                "video_normalization": norm_meta,
            }
        )
        ego_feat = (info_out.get("features") or {}).get("observation.images.ego")
        if isinstance(ego_feat, dict) and isinstance(ego_feat.get("info"), dict):
            ego_feat["info"]["video.fps"] = dataset_fps
            if canonical_wh is not None:
                ego_feat["shape"] = [canonical_wh[1], canonical_wh[0], 3]
        for dk in dropped_extra_cam_keys:
            shutil.rmtree(staging / "videos" / dk, ignore_errors=True)
            if isinstance(info_out.get("features"), dict):
                info_out["features"].pop(dk, None)
        (meta_dir / "info.json").write_text(json.dumps(info_out, indent=2), encoding="utf-8")

        global_stats: dict[str, Any] = {}
        for skey, acc_obj in stats_acc.items():
            if acc_obj.count > 0:
                global_stats[skey] = acc_obj.to_dict()
        (meta_dir / "stats.json").write_text(json.dumps(global_stats, indent=2), encoding="utf-8")
        (meta_dir / "episodes_stats.json").write_text(json.dumps(per_episode_stats, indent=2), encoding="utf-8")

        first_mod = next((d / "lerobot_v3" / "meta" / "modality.json" for d in episode_dirs if (d / "lerobot_v3" / "meta" / "modality.json").exists()), None)
        if first_mod is not None:
            shutil.copy2(first_mod, meta_dir / "modality.json")
        from src.egoannotate.groot_bridge import write_relative_stats_json
        write_relative_stats_json(meta_dir.parent, horizon=16)

        batch_card = {
            "schema_version": "4.0.0",
            "format": "lerobot_v3_sharded",
            "total_episodes": len(episode_rows),
            "total_frames": global_frame_cursor,
            "total_shards": shard_idx,
            "total_chunks": total_chunks_eff,
            "video_normalization": norm_meta,
            "skipped_episodes": skipped,
            "mean_robot_readiness_score": round(
                float(np.mean([r["robot_readiness_score"] for r in episode_rows])), 4
            ),
            "privacy_summary": {
                "all_episodes_privacy_pass": all(r["privacy_pass"] for r in episode_rows),
                "total_frames_blurred": int(sum(r["frames_blurred"] for r in episode_rows)),
                "total_verified_unblurred_faces": int(sum(r["verified_unblurred_faces"] for r in episode_rows)),
            },
            "replay_summary": {
                "episodes_sim_replay_ready": int(sum(1 for r in episode_rows if r["sim_replay_ready"])),
                "episodes_vla_training_ready": int(sum(1 for r in episode_rows if r["vla_training_ready"])),
                "total_episodes": len(episode_rows),
            },
            "consent_summary": {
                "statuses": sorted({r["consent_status"] for r in episode_rows}),
            },
        }
        (staging / "dataset_card.json").write_text(json.dumps(batch_card, indent=2), encoding="utf-8")

        gate_report: dict[str, Any] = {"passed": True, "skipped": not run_validation_gate}
        if run_validation_gate:
            gate_report = validate_lerobot_v3_dataset(staging, run_smoke_train=True, smoke_epochs=4)
            if not gate_report["passed"]:
                raise RuntimeError(f"Atomic sharding aborted — Layer 7 gate failed: {gate_report['errors']}")

        if out_final.exists():
            shutil.rmtree(out_final)
        staging.rename(out_final)

        if ledger_path is not None and ledger_path.exists():
            ledger = BatchStateLedger(ledger_path)
            for mid in accepted_manifests:
                if ledger.get(mid) is not None:
                    ledger.transition(mid, "SHARDED")

        return {
            "output_dir": str(out_final),
            "total_episodes": len(episode_rows),
            "total_frames": global_frame_cursor,
            "total_shards": shard_idx,
            "skipped": skipped,
            "validation_gate": gate_report,
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
