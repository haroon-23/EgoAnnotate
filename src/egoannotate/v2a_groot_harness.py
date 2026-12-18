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
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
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
            nn.Dropout(0.10),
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
            dropout=0.15,
            batch_first=True,
            activation="gelu",
        )
        self.fusion = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.action_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_model, self.chunk_size * self.action_dim),
        )
        _init_w = self.action_head[-1].weight
        if isinstance(_init_w, torch.Tensor):
            nn.init.normal_(_init_w, mean=0.0, std=0.02)
        _init_b = self.action_head[-1].bias
        if isinstance(_init_b, torch.Tensor):
            nn.init.zeros_(_init_b)
        self.persist_gate = nn.Parameter(torch.zeros(1, 1, self.action_dim))

    def forward(
        self,
        images: torch.Tensor,
        state: torch.Tensor,
        task_idx: torch.Tensor,
        prev_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_tok = self.visual_encoder(images).unsqueeze(1)
        s_tok = self.state_encoder(state).unsqueeze(1)
        t_tok = self.task_emb(task_idx.clamp(min=0, max=self.task_emb.num_embeddings - 1)).unsqueeze(1)
        tokens = torch.cat([v_tok, s_tok, t_tok], dim=1)
        fused = self.fusion(tokens).mean(dim=1)
        delta = self.action_head(fused).view(-1, self.chunk_size, self.action_dim)
        if prev_action is not None:
            anchor = prev_action.unsqueeze(1).expand(-1, self.chunk_size, -1)
            return torch.tanh(self.persist_gate) * anchor + delta
        return delta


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
        "isaac_groot_v3_to_v2_cli": [
            "python",
            "scripts/lerobot_conversion/convert_v3_to_v2.py",
            "--repo-id=screu/egocentric_v5",
            f"--root={ds_root.name}",
        ],
        "isaac_groot_finetune_cli": [
            "bash",
            "examples/finetune.sh",
            f"--base-model-path={base_model_id}",
            f"--dataset-path={ds_root.name}",
            "--embodiment-tag=NEW_EMBODIMENT",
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

    if backend == "groot_n17":
        if not shutil.which("lerobot-train"):
            report = {
                "schema": "egoannotate_v2a_benchmark_v1",
                "backend": "groot_n17",
                "dataset_name": ds_root.name,
                "groot_bundle": bundle,
                "fallback_refused": True,
                "error": "lerobot-train CLI not found on PATH; refusing silent fallback to local_v2a_chunk.",
                "benchmark_passed": False,
            }
            (dst / "V2A_BENCHMARK_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report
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
    tbl = pa.concat_tables([pq.read_table(p) for p in pqs], promote_options='default') if len(pqs) > 1 else pq.read_table(pqs[0])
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
    for i in range(n_rows - eff_horizon):
        if ep_ids[i] == ep_ids[i + eff_horizon - 1]:
            valid_starts.append(i)
    if len(valid_starts) > max_samples:
        step = max(1, len(valid_starts) // max_samples)
        valid_starts = valid_starts[::step][:max_samples]
    if len(valid_starts) < 6:
        raise ValueError(f"Insufficient contiguous frames for V2A chunk horizon={eff_horizon} (found {len(valid_starts)} samples)")

    video_cands = sorted((ds_root / "videos").rglob("*.mp4"))
    vid_arr = np.zeros((len(valid_starts), 3, 64, 64), dtype=np.float32)
    visual_ok = False
    if video_cands:
        if len(video_cands) == 1:
            cap_chk = cv2.VideoCapture(str(video_cands[0]))
            n_vid_f = int(cap_chk.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap_chk.release()
            use_global = len(set(ep_ids.tolist())) > 1 and n_vid_f >= n_rows
            req_idxs = [int(i) if use_global else int(frame_ids[i]) for i in valid_starts]
            arr0, ok0 = _sample_video_tensors(video_cands[0], req_idxs)
            if arr0 is not None and ok0:
                vid_arr = arr0
                visual_ok = True
        else:
            by_ep: dict[int, list[tuple[int, int]]] = {}
            for pos_i, start_i in enumerate(valid_starts):
                by_ep.setdefault(int(ep_ids[start_i]), []).append((pos_i, int(frame_ids[start_i])))
            any_ok = False
            for ep_i, pairs in sorted(by_ep.items()):
                vp = video_cands[ep_i] if 0 <= ep_i < len(video_cands) else video_cands[-1]
                arr_ep, ok_ep = _sample_video_tensors(vp, [fi for _, fi in pairs])
                if arr_ep is not None and ok_ep:
                    for k_row, (pos_i, _) in enumerate(pairs):
                        vid_arr[pos_i] = arr_ep[k_row]
                    any_ok = True
            visual_ok = any_ok

    raw_obs = np.stack([states[i] for i in valid_starts], axis=0)
    act_y = np.stack([actions[i : i + eff_horizon] for i in valid_starts], axis=0)
    prev_a = np.stack([actions[max(0, i - 1)] for i in valid_starts], axis=0)
    obs_x = np.concatenate([raw_obs, prev_a], axis=1)
    tsk_x = np.asarray([int(task_ids[i]) for i in valid_starts], dtype=np.int64)

    # Held-out episode split when >= 2 episodes exist; chronological 80/20 only for single-episode smoke
    start_eps = [int(ep_ids[i]) for i in valid_starts]
    uniq_eps = sorted(set(start_eps))
    split_strategy = "single_episode_chronological"
    if len(uniq_eps) >= 2:
        n_val_eps = max(1, round(len(uniq_eps) * 0.2))
        val_ep_set = set(uniq_eps[-n_val_eps:])
        tr_pos = [idx for idx, e in enumerate(start_eps) if e not in val_ep_set]
        va_pos = [idx for idx, e in enumerate(start_eps) if e in val_ep_set]
        if len(tr_pos) >= 4 and len(va_pos) >= 2:
            order = tr_pos + va_pos
            vid_arr = vid_arr[order]
            obs_x = obs_x[order]
            act_y = act_y[order]
            prev_a = prev_a[order]
            tsk_x = tsk_x[order]
            split = len(tr_pos)
            split_strategy = "held_out_episode"
        else:
            split = max(4, min(len(valid_starts) - 2, round(len(valid_starts) * 0.8)))
    else:
        split = max(4, min(len(valid_starts) - 2, round(len(valid_starts) * 0.8)))
    s_mean = obs_x[:split].mean(axis=0, keepdims=True)
    raw_s_std = obs_x[:split].std(axis=0, keepdims=True)
    s_std = np.where(raw_s_std < 1e-3, 1.0, raw_s_std)
    a_mean = act_y[:split].mean(axis=(0, 1), keepdims=True)
    raw_a_std = act_y[:split].std(axis=(0, 1), keepdims=True)
    a_std = np.where(raw_a_std < 1e-3, 1.0, raw_a_std)

    obs_norm = np.clip((obs_x - s_mean) / s_std, -8.0, 8.0)
    act_norm = np.clip((act_y - a_mean) / a_std, -8.0, 8.0)

    torch.manual_seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VideoActionChunkPolicy(
        obs_dim=int(obs_x.shape[1]),
        action_dim=int(actions.shape[1]),
        chunk_size=eff_horizon,
        d_model=64,
        num_tasks=int(max(int(tsk_x.max()) + 2, 16)),
    ).to(device)

    prev_a_norm = np.clip((prev_a - a_mean[:, 0, :]) / a_std[:, 0, :], -8.0, 8.0).astype(np.float32)
    tr_ds = TensorDataset(
        torch.from_numpy(vid_arr[:split]),
        torch.from_numpy(obs_norm[:split]),
        torch.from_numpy(tsk_x[:split]),
        torch.from_numpy(prev_a_norm[:split]),
        torch.from_numpy(act_norm[:split]),
    )
    va_img = torch.from_numpy(vid_arr[split:]).to(device)
    va_obs = torch.from_numpy(obs_norm[split:]).to(device)
    va_tsk = torch.from_numpy(tsk_x[split:]).to(device)
    va_prev = torch.from_numpy(prev_a_norm[split:]).to(device)
    va_act_norm = torch.from_numpy(act_norm[split:]).to(device)

    tr_loader = DataLoader(tr_ds, batch_size=max(2, min(int(batch_size), len(tr_ds))), shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(2, int(epochs)))
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    def _eval_val() -> tuple[float, float, float, bool]:
        model.eval()
        with torch.inference_mode():
            pred_n = model(va_img, va_obs, va_tsk, prev_action=va_prev)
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
        for b_img, b_obs, b_tsk, b_prev, b_act in tr_loader:
            b_img, b_obs, b_tsk, b_prev, b_act = (
                b_img.to(device), b_obs.to(device), b_tsk.to(device), b_prev.to(device), b_act.to(device)
            )
            opt.zero_grad(set_to_none=True)
            pred = model(b_img, b_obs, b_tsk, prev_action=b_prev)
            loss = loss_fn(pred, b_act)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        train_losses.append(round(ep_loss / max(n_b, 1), 6))

    val_final_loss, val_rmse, val_l1, finite_ok = _eval_val()
    zero_rmse = float(math.sqrt(np.mean((act_y[split:]) ** 2)))
    persist_pred = np.repeat(prev_a[split:][:, None, :], eff_horizon, axis=1)
    persist_rmse = float(math.sqrt(np.mean((persist_pred - act_y[split:]) ** 2)))
    ref_baseline = min(zero_rmse, persist_rmse)
    lift_pct = round(((ref_baseline - val_rmse) / max(ref_baseline, 1e-8)) * 100.0, 2)
    val_drop_pct = round(((val_init_loss - val_final_loss) / max(val_init_loss, 1e-8)) * 100.0, 2)

    ckpt_path = dst / "local_v2a_smoke.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_dim": int(obs_x.shape[1]),
            "action_dim": int(actions.shape[1]),
            "chunk_size": int(eff_horizon),
            "s_mean": s_mean.tolist(),
            "s_std": s_std.tolist(),
            "a_mean": a_mean.tolist(),
            "a_std": a_std.tolist(),
        },
        ckpt_path,
    )
    report = {
        "schema": "egoannotate_v2a_benchmark_v1",
        "backend": "local_v2a_chunk",
        "artifact_role": "trainability_smoke_policy_not_production_vla",
        "checkpoint_path": ckpt_path.name,
        "split_strategy": split_strategy,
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
        "benchmark_passed": bool(
            finite_ok
            and visual_ok
            and bundle["modality_validated"]
            and (val_final_loss < val_init_loss)
            and (val_rmse < zero_rmse)
        ),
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
