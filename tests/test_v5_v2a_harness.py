"""Unit & integration tests for EgoAnnotate v5.0 Video-to-Action harness, multi-channel export & cloud worker."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.egoannotate.cli import build_parser
from src.egoannotate.v2a_groot_harness import (
    VideoActionChunkPolicy,
    generate_groot_n17_training_bundle,
    run_v2a_benchmark,
)


def _create_synthetic_lerobot_v3(root: Path, n_frames: int = 80) -> Path:
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    vid_dir = root / "videos" / "observation.images.ego" / "chunk-000"
    vid_dir.mkdir(parents=True, exist_ok=True)

    mp4_p = vid_dir / "file-000.mp4"
    vw = cv2.VideoWriter(str(mp4_p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (96, 96))
    for i in range(n_frames):
        img = np.full((96, 96, 3), int((i * 3) % 200), dtype=np.uint8)
        cv2.circle(img, (20 + (i % 50), 48), 8, (40, 220, 80), -1)
        vw.write(img)
    vw.release()

    t = np.linspace(0.0, 2.0 * np.pi, n_frames, dtype=np.float32)
    obs = np.zeros((n_frames, 30), dtype=np.float32)
    obs[:, 0] = np.sin(t)
    obs[:, 1] = np.cos(t)
    obs[:, 15] = np.sin(t * 0.5)
    act = np.zeros((n_frames, 30), dtype=np.float32)
    act[:, 0] = 0.25 * np.cos(t)
    act[:, 1] = -0.25 * np.sin(t)
    canon = np.zeros((n_frames, 16), dtype=np.float32)
    canon[:, 0] = 0.25 * np.cos(t)
    canon[:, 1] = -0.25 * np.sin(t)
    canon[:, 2] = 0.10 * np.sin(t)

    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0] * n_frames, type=pa.int64()),
                "frame_index": pa.array(list(range(n_frames)), type=pa.int64()),
                "index": pa.array(list(range(n_frames)), type=pa.int64()),
                "timestamp": pa.array([round(i / 30.0, 6) for i in range(n_frames)], type=pa.float32()),
                "task_index": pa.array([0] * n_frames, type=pa.int64()),
                "subtask_index": pa.array([0] * n_frames, type=pa.int64()),
                "observation.state": pa.array([row.tolist() for row in obs]),
                "action": pa.array([row.tolist() for row in act]),
                "action.canonical_delta": pa.array([row.tolist() for row in canon]),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )

    info = {
        "codebase_version": "v3.0",
        "fps": 30.0,
        "total_episodes": 1,
        "total_frames": n_frames,
        "features": {
            "observation.images.ego": {"dtype": "video", "shape": [96, 96, 3]},
            "observation.state": {"dtype": "float32", "shape": [30]},
            "action": {"dtype": "float32", "shape": [30]},
            "action.canonical_delta": {"dtype": "float32", "shape": [16]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    modality = {
        "state": {"left_wrist_pos": {"start": 0, "end": 3}, "right_wrist_pos": {"start": 15, "end": 18}},
        "action": {
            "left_wrist_delta": {"start": 0, "end": 15, "absolute": False},
            "canonical_bimanual_se3_delta": {"original_key": "action.canonical_delta", "start": 0, "end": 16, "absolute": False},
        },
        "video": {"ego_view": {"original_key": "observation.images.ego"}},
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }
    (root / "meta" / "modality.json").write_text(json.dumps(modality, indent=2), encoding="utf-8")
    return root


def test_v2a_benchmark_trains_visuomotor_policy_and_emits_groot_bundle(tmp_path: Path) -> None:
    ds_dir = _create_synthetic_lerobot_v3(tmp_path / "lerobot_v3_sample", n_frames=84)
    out_dir = tmp_path / "v2a_out"
    rep = run_v2a_benchmark(ds_dir, out_dir, epochs=10, horizon=8, batch_size=8)

    assert rep["schema"] == "egoannotate_v2a_benchmark_v1"
    assert rep["visual_stream_used"] is True
    assert rep["finite_predictions"] is True
    assert rep["train_loss_decreased"] is True
    assert rep["val_loss_decreased"] is True
    assert rep["groot_bundle"]["modality_validated"] is True
    assert rep["benchmark_passed"] is True
    assert (out_dir / "V2A_BENCHMARK_REPORT.json").exists()
    assert (out_dir / "local_v2a_smoke.pt").exists()
    assert (out_dir / "groot_n17_train_config.json").exists()
    assert (out_dir / "run_groot_n17_finetune.sh").exists()
    assert "/Users/" not in (out_dir / "V2A_BENCHMARK_REPORT.json").read_text(encoding="utf-8")


def test_cli_exposes_v5_export_tiers_and_v2a_benchmark() -> None:
    parser = build_parser()
    args_run = parser.parse_args(["run", "demo.mp4", "--out", "out_dir", "--export-tier", "train_only"])
    assert args_run.export_tier == "train_only"
    args_v2a = parser.parse_args(["v2a-benchmark", "ds_dir", "--out", "v2a_dir", "--horizon", "16"])
    assert args_v2a.command == "v2a-benchmark" and args_v2a.horizon == 16


def test_v5_cloud_worker_script_syntax() -> None:
    res = subprocess.run(["bash", "-n", "scripts/run_v5_cloud_worker.sh"], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert Path("docker/Dockerfile.v5_cuda128").exists()


def test_cli_accepts_gpu_v5_sota_profile_across_subcommands() -> None:
    parser = build_parser()
    assert parser.parse_args(["run", "clip.mp4", "--out", "o", "--profile", "gpu_v5_sota"]).profile == "gpu_v5_sota"
    assert parser.parse_args(["batch-gpu", "in_dir", "--out", "o", "--profile", "gpu_v5_sota"]).profile == "gpu_v5_sota"
    assert parser.parse_args(["ray-batch", "in_dir", "--out", "o", "--profile", "gpu_v5_sota"]).profile == "gpu_v5_sota"


def test_v2a_groot_n17_refuses_silent_fallback_when_cli_missing(tmp_path: Path, monkeypatch) -> None:
    import shutil
    ds_dir = _create_synthetic_lerobot_v3(tmp_path / "lerobot_v3_groot", n_frames=40)
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    rep = run_v2a_benchmark(ds_dir, tmp_path / "v2a_groot_out", backend="groot_n17")
    assert rep["backend"] == "groot_n17"
    assert rep["fallback_refused"] is True
    assert rep["benchmark_passed"] is False
