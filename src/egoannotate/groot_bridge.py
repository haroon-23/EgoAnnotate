"""Frontier VLA utilities: H=16 relative action-chunk stats, strict GR00T modality validator & lossless v2.1 bridge."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def _col_to_2d(table: pa.Table, col_name: str) -> np.ndarray | None:
    if col_name not in table.column_names:
        return None
    arr = np.asarray(table[col_name].to_pylist(), dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0 else None


def _summarize_2d(mat: np.ndarray) -> dict[str, Any]:
    return {
        "mean": [round(float(x), 6) for x in np.mean(mat, axis=0)],
        "std": [round(float(x), 6) for x in np.maximum(np.std(mat, axis=0), 1e-6)],
        "min": [round(float(x), 6) for x in np.min(mat, axis=0)],
        "max": [round(float(x), 6) for x in np.max(mat, axis=0)],
        "q01": [round(float(x), 6) for x in np.percentile(mat, 1, axis=0)],
        "q99": [round(float(x), 6) for x in np.percentile(mat, 99, axis=0)],
        "count": [int(mat.shape[0])],
    }


def write_relative_stats_json(dataset_dir: Path, *, horizon: int = 16) -> dict[str, Any]:
    """Compute horizon-H episode-boundary-safe relative action/state chunk stats (`meta/relative_stats.json`)."""
    root = Path(dataset_dir)
    pqs = sorted((root / "data").rglob("*.parquet"))
    if not pqs:
        return {}
    tables = [pq.read_table(p) for p in pqs]
    ep_ids_all = np.concatenate([np.asarray(t["episode_index"].to_pylist(), dtype=np.int64) for t in tables])
    candidate_cols = [
        c for c in tables[0].column_names
        if c in ("observation.state", "observation.state_ego_gravity", "action", "action.canonical_delta", "action.chunk_relative_se3")
        or (c.startswith("retargeted.") and (c.endswith((".qpos", ".action"))))
    ]
    rel_stats: dict[str, Any] = {"horizon": int(horizon), "features": {}}
    for col in candidate_cols:
        chunks_list: list[np.ndarray] = []
        mats = [_col_to_2d(t, col) for t in tables]
        if any(m is None for m in mats):
            continue
        full = np.concatenate([m for m in mats if m is not None], axis=0)
        is_state = col in ("observation.state", "observation.state_ego_gravity") or col.endswith(".qpos")
        for ep in np.unique(ep_ids_all):
            ep_mat = full[ep_ids_all == ep]
            n = ep_mat.shape[0]
            if n < 2:
                continue
            max_h = min(int(horizon), n - 1)
            if is_state:
                for step in (1, max(1, max_h // 2), max_h):
                    if step < n:
                        chunks_list.append(ep_mat[step:] - ep_mat[:-step])
            else:
                # Cumulative relative action displacement over horizons [1, H/2, H]
                csum = np.vstack([np.zeros((1, ep_mat.shape[1]), dtype=np.float64), np.cumsum(ep_mat, axis=0)])
                for step in (1, max(1, max_h // 2), max_h):
                    if step <= n:
                        chunks_list.append(csum[step:] - csum[:-step])
        if chunks_list:
            stacked = np.concatenate(chunks_list, axis=0)
            if np.all(np.isfinite(stacked)):
                rel_stats["features"][col] = _summarize_2d(stacked)
    out_p = root / "meta" / "relative_stats.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rel_stats, indent=2), encoding="utf-8")
    return rel_stats


def validate_groot_modality_json(dataset_dir: Path) -> dict[str, Any]:
    """Strictly verify GR00T N1.7 `meta/modality.json` index slices against Parquet & `meta/info.json`."""
    root = Path(dataset_dir)
    mod_p = root / "meta" / "modality.json"
    info_p = root / "meta" / "info.json"
    pqs = sorted((root / "data").rglob("*.parquet"))
    errors: list[str] = []
    if not mod_p.exists():
        return {"passed": False, "errors": ["missing_modality_json"]}
    if not info_p.exists() or not pqs:
        return {"passed": False, "errors": ["missing_info_or_parquet"]}
    mod = json.loads(mod_p.read_text(encoding="utf-8"))
    info = json.loads(info_p.read_text(encoding="utf-8"))
    tbl = pq.read_table(pqs[0])
    features = info.get("features") or {}
    col_dims: dict[str, int] = {}
    for c in tbl.column_names:
        m = _col_to_2d(tbl, c) if c not in ("episode_index", "frame_index", "index", "task_index", "subtask_index", "timestamp") else None
        if m is not None:
            col_dims[c] = int(m.shape[1])

    for req_sec in ("state", "action", "video", "annotation"):
        if req_sec not in mod or not isinstance(mod[req_sec], dict) or not mod[req_sec]:
            errors.append(f"missing_or_empty_section:{req_sec}")
    for sec, default_key in (("state", "observation.state"), ("action", "action")):
        for name, spec in (mod.get(sec) or {}).items():
            orig = str(spec.get("original_key", default_key))
            if orig not in col_dims:
                errors.append(f"{sec}.{name}:missing_parquet_column:{orig}")
                continue
            st, en = int(spec.get("start", -1)), int(spec.get("end", -1))
            if not (0 <= st < en <= col_dims[orig]):
                errors.append(f"{sec}.{name}:invalid_slice:[{st},{en}]_for_dim_{col_dims[orig]}")
    for vname, spec in (mod.get("video") or {}).items():
        vk = str(spec.get("original_key", ""))
        if vk not in features:
            errors.append(f"video.{vname}:missing_info_feature:{vk}")
    for aname, spec in (mod.get("annotation") or {}).items():
        ak = str(spec.get("original_key", ""))
        if ak not in tbl.column_names:
            errors.append(f"annotation.{aname}:missing_parquet_column:{ak}")
    rel_p = root / "meta" / "relative_stats.json"
    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "has_relative_stats": rel_p.exists(),
        "validated_sections": sorted(mod.keys()),
    }


def export_groot_v2_bridge(lerobot_v3_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Convert a single- or multi-episode LeRobot v3.0 dataset into GR00T N1.7 v2.1 layout with zero pixel re-encoding."""
    src = Path(lerobot_v3_dir).resolve()
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    meta_dst = dst / "meta"
    meta_dst.mkdir(parents=True, exist_ok=True)

    info = json.loads((src / "meta" / "info.json").read_text(encoding="utf-8"))
    ep_pqs = sorted((src / "meta" / "episodes").rglob("*.parquet"))
    ep_rows: list[dict[str, Any]] = []
    for ep_pf in ep_pqs:
        ep_rows.extend(pq.read_table(ep_pf).to_pylist())
    ep_rows.sort(key=lambda r: int(r["episode_index"]))

    tasks_tbl = pq.read_table(src / "meta" / "tasks.parquet")
    tasks_rows = tasks_tbl.to_pylist()
    (meta_dst / "tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": int(r["task_index"]), "task": str(r["task"])}) for r in tasks_rows) + "\n",
        encoding="utf-8",
    )

    # Group source video files by how many episodes share each mp4 so single-episode files use instant file copy
    vid_ref_counts: dict[tuple[int, int], int] = {}
    for r in ep_rows:
        vk = (int(r.get("videos/observation.images.ego/chunk_index", 0)), int(r.get("videos/observation.images.ego/file_index", 0)))
        vid_ref_counts[vk] = vid_ref_counts.get(vk, 0) + 1

    data_cache: dict[tuple[int, int], pa.Table] = {}
    ffmpeg = shutil.which("ffmpeg")
    ep_jsonl_lines: list[str] = []
    for r in ep_rows:
        ep_idx = int(r["episode_index"])
        ep_chunk = ep_idx // max(int(info.get("chunks_size", 1000)), 1)
        d_key = (int(r.get("data/chunk_index", 0)), int(r.get("data/file_index", 0)))
        if d_key not in data_cache:
            data_cache[d_key] = pq.read_table(src / "data" / f"chunk-{d_key[0]:03d}" / f"file-{d_key[1]:03d}.parquet")
        src_tbl = data_cache[d_key]
        ep_idx_col = np.asarray(src_tbl["episode_index"].to_pylist(), dtype=np.int64)
        ep_tbl = src_tbl.take(pa.array(np.flatnonzero(ep_idx_col == ep_idx)))
        d_out = dst / "data" / f"chunk-{ep_chunk:03d}" / f"episode_{ep_idx:06d}.parquet"
        d_out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(ep_tbl, d_out, compression="zstd")

        video_keys = sorted(
            fk for fk, fm in (info.get("features") or {}).items()
            if isinstance(fm, dict) and fm.get("dtype") == "video"
        ) or ["observation.images.ego"]
        for vk_name in video_keys:
            v_key = (int(r.get(f"videos/{vk_name}/chunk_index", r.get("videos/observation.images.ego/chunk_index", 0))),
                     int(r.get(f"videos/{vk_name}/file_index", r.get("videos/observation.images.ego/file_index", 0))))
            v_src = src / "videos" / vk_name / f"chunk-{v_key[0]:03d}" / f"file-{v_key[1]:03d}.mp4"
            v_out = dst / "videos" / f"chunk-{ep_chunk:03d}" / vk_name / f"episode_{ep_idx:06d}.mp4"
            v_out.parent.mkdir(parents=True, exist_ok=True)
            if v_src.exists():
                if vid_ref_counts.get(v_key, 1) == 1 or not ffmpeg:
                    shutil.copy2(v_src, v_out)
                else:
                    t0 = float(r.get(f"videos/{vk_name}/from_timestamp", r.get("videos/observation.images.ego/from_timestamp", 0.0)))
                    t1 = float(r.get(f"videos/{vk_name}/to_timestamp", r.get("videos/observation.images.ego/to_timestamp", 0.0)))
                    subprocess.run(
                        [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{t0:.6f}", "-to", f"{t1:.6f}", "-i", str(v_src), "-c", "copy", str(v_out)],
                        check=True,
                    )
        ep_jsonl_lines.append(json.dumps({"episode_index": ep_idx, "tasks": list(r.get("tasks") or []), "length": int(ep_tbl.num_rows)}))

    (meta_dst / "episodes.jsonl").write_text("\n".join(ep_jsonl_lines) + "\n", encoding="utf-8")
    for fn in ("stats.json", "episodes_stats.json", "modality.json", "relative_stats.json"):
        sp = src / "meta" / fn
        if sp.exists():
            shutil.copy2(sp, meta_dst / fn)
    if not (meta_dst / "relative_stats.json").exists():
        write_relative_stats_json(dst, horizon=16)

    v2_info = json.loads(json.dumps(info))
    v2_info.update({
        "codebase_version": "v2.1",
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    })
    (meta_dst / "info.json").write_text(json.dumps(v2_info, indent=2), encoding="utf-8")
    val = validate_groot_modality_json(dst)
    return {"out_dir": str(dst), "episodes": len(ep_rows), "codebase_version": "v2.1", "modality_validation": val}
