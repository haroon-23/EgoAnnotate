"""Video-to-Action (V2A) visuomotor chunking benchmark & NVIDIA Isaac GR00T N1.7 fine-tuning harness."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.egoannotate.groot_bridge import validate_groot_modality_json, write_relative_stats_json
from src.egoannotate.registry import register_backend
from src.egoannotate.schemas import EpisodeIR


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_multichannel_annotations(ir: EpisodeIR) -> dict[str, Any]:
    """Emit GR00T N1.7 multi-channel hierarchical annotations (coarse_task, subtask_skill, grasp_phase, object)."""
    segments_out: list[dict[str, Any]] = []
    for seg in ir.segments:
        obj = seg.target_objects[0] if seg.target_objects else "none"
        is_recovery = any(tok in seg.semantic_description.lower() for tok in ("recover", "retry", "adjust", "reposition", "drop"))
        grasp_phase = (
            "contact_hold"
            if seg.verb in ("grasp", "pick", "transport", "manipulate", "pour_tilt", "handover")
            else ("approach" if seg.verb == "reach" else ("release" if seg.verb in ("place", "release") else "idle"))
        )
        segments_out.append(
            {
                "segment_id": int(seg.segment_id),
                "start_frame": int(seg.start_frame),
                "end_frame": int(seg.end_frame),
                "start_s": round(float(seg.start_s), 4),
                "end_s": round(float(seg.end_s), 4),
                "coarse_task": str(ir.language.task_goal),
                "subtask_skill": str(seg.semantic_description),
                "verb": str(seg.verb),
                "grasp_phase": grasp_phase,
                "grasp_type": str(seg.grasp_type),
                "acting_hand": str(seg.acting_hand),
                "object_in_hand": str(obj),
                "bimanual_coordination": str(seg.bimanual_coordination),
                "recovery_flag": bool(is_recovery),
                "geometry_agreement_score": round(float(seg.geometry_agreement_score), 4),
            }
        )
    return {
        "schema": "egoannotate_multichannel_v1",
        "episode_id": str(ir.episode_id),
        "coarse_task": str(ir.language.task_goal),
        "domain_taxonomy": str(ir.language.domain_taxonomy),
        "environment_tag": str(ir.language.environment_tag),
        "segment_count": len(segments_out),
        "segments": segments_out,
    }


def _sample_video_tensors(mp4_path: Path, frame_indices: list[int], size_hw: tuple[int, int] = (64, 64)) -> tuple[np.ndarray | None, bool]:
    """Decode requested RGB frames from a LeRobot MP4 into float32 (N, 3, H, W) in [0, 1]."""
    if not mp4_path.exists() or not frame_indices:
        return None, False
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return None, False
    want = set(frame_indices)
    max_idx = max(frame_indices)
    decoded: dict[int, np.ndarray] = {}
    idx = 0
    try:
        while idx <= max_idx:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if idx in want:
                rgb = cv2.cvtColor(cv2.resize(bgr, (size_hw[1], size_hw[0]), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                decoded[idx] = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)
            idx += 1
    finally:
        cap.release()
    if not decoded:
        return None, False
    fallback = next(iter(decoded.values()))
    arr = np.stack([decoded.get(fi, fallback) for fi in frame_indices], axis=0)
    return arr, True


class VideoActionChunkPolicy(nn.Module):
    """Visuomotor Video-to-Action chunking policy fusing RGB observations, proprioception & task conditioning."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        chunk_size: int = 16,
        d_model: int = 128,
        num_tasks: int = 64,
    ) -> None:
        super().__init__()
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.visual_encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(32 * 16, d_model),
            nn.LayerNorm(d_model),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(obs_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        self.task_emb = nn.Embedding(max(2, num_tasks), d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            batch_first=True,
            activation="gelu",
        )
        self.fusion = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.action_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.chunk_size * self.action_dim),
        )

    def forward(self, images: torch.Tensor, state: torch.Tensor, task_idx: torch.Tensor) -> torch.Tensor:
        v_tok = self.visual_encoder(images).unsqueeze(1)
        s_tok = self.state_encoder(state).unsqueeze(1)
        t_tok = self.task_emb(task_idx.clamp(min=0, max=self.task_emb.num_embeddings - 1)).unsqueeze(1)
        tokens = torch.cat([v_tok, s_tok, t_tok], dim=1)
        fused = self.fusion(tokens).mean(dim=1)
        return self.action_head(fused).view(-1, self.chunk_size, self.action_dim)


def generate_groot_n17_training_bundle(
    dataset_dir: Path,
    out_dir: Path,
    *,
    base_model_id: str = "nvidia/GR00T-N1.7-3B",
    embodiment_tag: str = "new_embodiment",
    horizon: int = 16,
) -> dict[str, Any]:
    """Validate LeRobot v3.0 dataset and emit reproducible NVIDIA Isaac GR00T N1.7 fine-tuning configs."""
    ds_root = Path(dataset_dir).resolve()
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    if not (ds_root / "meta" / "relative_stats.json").exists():
        write_relative_stats_json(ds_root, horizon=horizon)
    mod_check = validate_groot_modality_json(ds_root)
    info = json.loads((ds_root / "meta" / "info.json").read_text(encoding="utf-8")) if (ds_root / "meta" / "info.json").exists() else {}

    pqs = sorted((ds_root / "data").rglob("*.parquet"))
    shard_digests = {str(p.relative_to(ds_root)): _sha256_file(p) for p in pqs}
    for meta_fn in ("meta/info.json", "meta/modality.json", "meta/relative_stats.json", "meta/multichannel_annotations.json"):
        mp = ds_root / meta_fn
        if mp.exists():
            shard_digests[meta_fn] = _sha256_file(mp)

    cfg_payload = {
        "schema": "screu_groot_n17_train_config_v1",
        "base_model_id": base_model_id,
        "code_license": "Apache-2.0",
        "weights_license": "NVIDIA-Open-Model-License",
        "embodiment_tag": embodiment_tag,
        "action_space": "relative_eef_delta_and_retargeted",
        "action_horizon": int(horizon),
        "fps": float(info.get("fps", 30.0)),
        "total_episodes": int(info.get("total_episodes", 0)),
        "total_frames": int(info.get("total_frames", 0)),
        "modality_validated": bool(mod_check.get("passed", False)),
        "modality_errors": list(mod_check.get("errors") or []),
        "dataset_sha256_manifest": shard_digests,
        "lerobot_train_cli": [
            "lerobot-train",
            "--policy.type=groot",
            f"--policy.base_model_path={base_model_id}",
            f"--policy.n_action_steps={int(horizon)}",
            "--policy.tune_projector=true",
            "--policy.tune_diffusion_model=true",
            "--batch_size=32",
            "--steps=20000",
        ],
    }
    cfg_path = dst / "groot_n17_train_config.json"
    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    sh_path = dst / "run_groot_n17_finetune.sh"
    sh_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'DATASET_DIR="${1:?Pass path to LeRobot v3.0 dataset directory}"\n'
        'OUT_DIR="${2:-./groot_n17_checkpoints}"\n'
        "lerobot-train \\\n"
        '  --dataset.repo_id="screu/egocentric_v5" \\\n'
        '  --dataset.root="${DATASET_DIR}" \\\n'
        "  --policy.type=groot \\\n"
        f'  --policy.base_model_path="{base_model_id}" \\\n'
        f"  --policy.n_action_steps={int(horizon)} \\\n"
        "  --policy.tune_projector=true \\\n"
        "  --policy.tune_diffusion_model=true \\\n"
        '  --output_dir="${OUT_DIR}"\n',
        encoding="utf-8",
    )
    sh_path.chmod(0o755)
    return {
        "config_path": cfg_path.name,
        "train_script": sh_path.name,
        "modality_validated": bool(mod_check.get("passed", False)),
        "modality_errors": list(mod_check.get("errors") or []),
        "shard_count": len(pqs),
    }


def run_v2a_benchmark(
    dataset_dir: Path,
    out_dir: Path,
    *,
    backend: str = "local_v2a_chunk",
    action_column: str = "action.canonical_delta",
    horizon: int = 16,
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 2e-3,
    max_samples: int = 512,
    seed: int = 42,
) -> dict[str, Any]:
    """Train & evaluate a real visuomotor Video-to-Action chunking policy on LeRobot v3.0 data with held-out val lift."""
    ds_root = Path(dataset_dir).resolve()
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)

    bundle = generate_groot_n17_training_bundle(ds_root, dst, horizon=horizon)

    if backend == "groot_n17" and shutil.which("lerobot-train"):
        cmd = [
            "bash",
            str(dst / "run_groot_n17_finetune.sh"),
            str(ds_root),
            str(dst / "groot_n17_run"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        report = {
            "schema": "egoannotate_v2a_benchmark_v1",
            "backend": "groot_n17",
            "dataset_name": ds_root.name,
            "groot_bundle": bundle,
            "external_returncode": int(res.returncode),
            "benchmark_passed": bool(res.returncode == 0 and bundle["modality_validated"]),
        }
        (dst / "V2A_BENCHMARK_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    pqs = sorted((ds_root / "data").rglob("*.parquet"))
    if not pqs:
        raise FileNotFoundError(f"No Parquet shards found under {ds_root / 'data'}")
    tbl = pq.read_table(pqs[0])
    act_col = action_column if action_column in tbl.column_names else "action"
    state_col = "observation.state_ego_gravity" if "observation.state_ego_gravity" in tbl.column_names else "observation.state"

    states = np.asarray(tbl[state_col].to_pylist(), dtype=np.float32)
    actions = np.asarray(tbl[act_col].to_pylist(), dtype=np.float32)
    ep_ids = np.asarray(tbl["episode_index"].to_pylist(), dtype=np.int64)
    task_ids = np.asarray(tbl["task_index"].to_pylist(), dtype=np.int64) if "task_index" in tbl.column_names else np.zeros(len(states), dtype=np.int64)
    frame_ids = np.asarray(tbl["frame_index"].to_pylist(), dtype=np.int64) if "frame_index" in tbl.column_names else np.arange(len(states), dtype=np.int64)

    n_rows = len(states)
    eff_horizon = max(2, min(int(horizon), max(2, n_rows // 4)))
    valid_starts: list[int] = []
    for i in range(0, n_rows - eff_horizon):
        if ep_ids[i] == ep_ids[i + eff_horizon - 1]:
            valid_starts.append(i)
    if len(valid_starts) > max_samples:
        step = max(1, len(valid_starts) // max_samples)
        valid_starts = valid_starts[::step][:max_samples]
    if len(valid_starts) < 6:
        raise ValueError(f"Insufficient contiguous frames for V2A chunk horizon={eff_horizon} (found {len(valid_starts)} samples)")

    video_cands = sorted((ds_root / "videos").rglob("*.mp4"))
    vid_arr, visual_ok = _sample_video_tensors(video_cands[0], [int(frame_ids[i]) for i in valid_starts]) if video_cands else (None, False)
    if vid_arr is None:
        vid_arr = np.zeros((len(valid_starts), 3, 64, 64), dtype=np.float32)

    obs_x = np.stack([states[i] for i in valid_starts], axis=0)
    act_y = np.stack([actions[i : i + eff_horizon] for i in valid_starts], axis=0)
    prev_a = np.stack([actions[max(0, i - 1)] for i in valid_starts], axis=0)
    tsk_x = np.asarray([int(task_ids[i]) for i in valid_starts], dtype=np.int64)

    # Strict chronological split: first 80% train, last 20% held-out validation (zero leakage)
    split = max(4, min(len(valid_starts) - 2, int(round(len(valid_starts) * 0.8))))
    s_mean = obs_x[:split].mean(axis=0, keepdims=True)
    s_std = np.maximum(obs_x[:split].std(axis=0, keepdims=True), 1e-5)
    a_mean = act_y[:split].mean(axis=(0, 1), keepdims=True)
    a_std = np.maximum(act_y[:split].std(axis=(0, 1), keepdims=True), 1e-5)

    obs_norm = (obs_x - s_mean) / s_std
    act_norm = (act_y - a_mean) / a_std

    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoActionChunkPolicy(
        obs_dim=int(obs_x.shape[1]),
        action_dim=int(actions.shape[1]),
        chunk_size=eff_horizon,
        num_tasks=int(max(int(tsk_x.max()) + 2, 16)),
    ).to(device)

    tr_ds = TensorDataset(
        torch.from_numpy(vid_arr[:split]),
        torch.from_numpy(obs_norm[:split]),
        torch.from_numpy(tsk_x[:split]),
        torch.from_numpy(act_norm[:split]),
    )
    va_img = torch.from_numpy(vid_arr[split:]).to(device)
    va_obs = torch.from_numpy(obs_norm[split:]).to(device)
    va_tsk = torch.from_numpy(tsk_x[split:]).to(device)
    va_act_norm = torch.from_numpy(act_norm[split:]).to(device)

    tr_loader = DataLoader(tr_ds, batch_size=max(2, min(int(batch_size), len(tr_ds))), shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    def _eval_val() -> tuple[float, float, float, bool]:
        model.eval()
        with torch.inference_mode():
            pred_n = model(va_img, va_obs, va_tsk)
            v_loss = float(loss_fn(pred_n, va_act_norm).item())
            finite = bool(torch.isfinite(pred_n).all().item())
            pred_denorm = pred_n.detach().cpu().numpy() * a_std + a_mean
            rmse = float(math.sqrt(np.mean((pred_denorm - act_y[split:]) ** 2)))
            l1 = float(np.mean(np.abs(pred_denorm - act_y[split:])))
        return v_loss, rmse, l1, finite

    val_init_loss, _, _, _ = _eval_val()
    train_losses: list[float] = []
    for _ in range(max(2, int(epochs))):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for b_img, b_obs, b_tsk, b_act in tr_loader:
            b_img, b_obs, b_tsk, b_act = b_img.to(device), b_obs.to(device), b_tsk.to(device), b_act.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(b_img, b_obs, b_tsk)
            loss = loss_fn(pred, b_act)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        train_losses.append(round(ep_loss / max(n_b, 1), 6))

    val_final_loss, val_rmse, val_l1, finite_ok = _eval_val()
    zero_rmse = float(math.sqrt(np.mean((act_y[split:]) ** 2)))
    persist_pred = np.repeat(prev_a[split:][:, None, :], eff_horizon, axis=1)
    persist_rmse = float(math.sqrt(np.mean((persist_pred - act_y[split:]) ** 2)))
    ref_baseline = min(zero_rmse, persist_rmse)
    lift_pct = round(((ref_baseline - val_rmse) / max(ref_baseline, 1e-8)) * 100.0, 2)
    val_drop_pct = round(((val_init_loss - val_final_loss) / max(val_init_loss, 1e-8)) * 100.0, 2)

    report = {
        "schema": "egoannotate_v2a_benchmark_v1",
        "backend": "local_v2a_chunk",
        "device": str(device),
        "dataset_name": ds_root.name,
        "state_column": state_col,
        "action_column": act_col,
        "visual_stream_used": bool(visual_ok),
        "horizon": int(eff_horizon),
        "train_samples": int(split),
        "val_samples": int(len(valid_starts) - split),
        "train_initial_loss": train_losses[0],
        "train_final_loss": train_losses[-1],
        "val_initial_loss": round(val_init_loss, 6),
        "val_final_loss": round(val_final_loss, 6),
        "val_loss_drop_pct": val_drop_pct,
        "val_chunk_rmse": round(val_rmse, 6),
        "val_chunk_l1": round(val_l1, 6),
        "zero_baseline_val_rmse": round(zero_rmse, 6),
        "persistence_baseline_val_rmse": round(persist_rmse, 6),
        "relative_val_lift_over_best_baseline_pct": lift_pct,
        "train_loss_decreased": bool(train_losses[-1] < train_losses[0]),
        "val_loss_decreased": bool(val_final_loss < val_init_loss),
        "beats_zero_baseline": bool(val_rmse < zero_rmse),
        "beats_persistence_baseline": bool(val_rmse < persist_rmse),
        "finite_predictions": bool(finite_ok),
        "groot_bundle": bundle,
        "benchmark_passed": bool(finite_ok and bundle["modality_validated"] and (val_final_loss < val_init_loss)),
    }
    (dst / "V2A_BENCHMARK_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


@register_backend(
    stage="v2a_policy",
    name="groot_n17_v2a_apache",
    code_license="Apache-2.0",
    weights_license="NVIDIA-Open-Model-License",
    requires_gpu=True,
    notes="NVIDIA Isaac GR00T N1.7 fine-tuning harness & built-in visuomotor action-chunking evaluator.",
    license_url="https://github.com/NVIDIA/Isaac-GR00T/blob/main/LICENSE",
)
def build_groot_n17_v2a_apache(**_kwargs: Any) -> dict[str, Any]:
    return {
        "backend": "groot_n17_v2a_apache",
        "code_license": "Apache-2.0",
        "weights_license": "NVIDIA-Open-Model-License",
        "requires_cuda": True,
    }
