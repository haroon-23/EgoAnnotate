"""End-to-end open-source PyTorch action-chunking policy training smoke test over LeRobot v3 Parquet exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset



def _pt_col_to_np(col: pa.ChunkedArray | pa.Array, dtype: Any) -> np.ndarray:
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


class LeRobotV3ChunkDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Loads exported LeRobot v3 Parquet shard(s) with episode-boundary-safe action chunks."""

    def __init__(self, parquet_path: Path | list[Path], chunk_size: int = 8) -> None:
        if isinstance(parquet_path, list):
            paths = sorted(Path(p) for p in parquet_path)
        else:
            p0 = Path(parquet_path)
            paths = sorted(p0.rglob("*.parquet")) if p0.is_dir() else [p0]
        if not paths:
            raise FileNotFoundError(f"No Parquet shards found at: {parquet_path}")

        states, tactiles, actions, ep_ids = [], [], [], []
        for pf in paths:
            table = pq.read_table(pf)
            states.append(_pt_col_to_np(table["observation.state"], np.float32))
            tactiles.append(_pt_col_to_np(table["observation.tactile"], np.float32))
            actions.append(_pt_col_to_np(table["action"], np.float32))
            if "episode_index" in table.column_names:
                ep_ids.append(_pt_col_to_np(table["episode_index"], np.int64))
            else:
                ep_ids.append(np.zeros(table.num_rows, dtype=np.int64))

        self.parquet_paths = paths
        self.state = np.concatenate(states, axis=0)
        self.tactile = np.concatenate(tactiles, axis=0)
        self.action = np.concatenate(actions, axis=0)
        self.episode_index = np.concatenate(ep_ids, axis=0)
        self.chunk_size = int(chunk_size)

        self.obs = np.concatenate([self.state, self.tactile], axis=1)
        self.obs_mean = self.obs.mean(axis=0, keepdims=True)
        self.obs_std = np.maximum(self.obs.std(axis=0, keepdims=True), 1e-4)
        self.act_mean = self.action.mean(axis=0, keepdims=True)
        self.act_std = np.maximum(self.action.std(axis=0, keepdims=True), 1e-4)

        self.obs_norm = ((self.obs - self.obs_mean) / self.obs_std).astype(np.float32)
        self.act_norm = ((self.action - self.act_mean) / self.act_std).astype(np.float32)

        # Restrict chunk start indices so chunks never cross episode boundaries (vectorized)
        n_total = len(self.obs_norm)
        valid_starts: list[int] = []
        if n_total >= self.chunk_size:
            same_ep = self.episode_index[: n_total - self.chunk_size + 1] == self.episode_index[self.chunk_size - 1 :]
            valid_starts = np.flatnonzero(same_ep).tolist()
        if not valid_starts and n_total > 0:
            valid_starts = [0]
        self.valid_starts = valid_starts
        self.valid_len = len(self.valid_starts)

    def __len__(self) -> int:
        return self.valid_len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.valid_starts[idx]
        obs_t = torch.from_numpy(self.obs_norm[start])
        chunk = self.act_norm[start : start + self.chunk_size]
        if chunk.shape[0] < self.chunk_size:
            pad = np.repeat(chunk[-1:], self.chunk_size - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        act_chunk = torch.from_numpy(chunk)
        return obs_t, act_chunk


class ActionChunkPolicyNet(nn.Module):
    """Lightweight open-source PyTorch action-chunking policy network (obs -> [chunk_size, action_dim])."""

    def __init__(self, obs_dim: int, action_dim: int, chunk_size: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, chunk_size * action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.net(obs)
        return out.view(-1, self.chunk_size, self.action_dim)


def run_policy_training_smoke(
    lerobot_dir: Path,
    *,
    chunk_size: int = 8,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    max_shards: int = 8,
) -> dict[str, Any]:
    """Train ActionChunkPolicyNet on exported LeRobot v3 data and verify real loss convergence."""
    parquet_files = sorted((lerobot_dir / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"LeRobot v3 parquet not found under: {lerobot_dir / 'data'}")
    if max_shards > 0 and len(parquet_files) > max_shards:
        pick = np.linspace(0, len(parquet_files) - 1, max_shards, dtype=int)
        selected_shards = [parquet_files[int(i)] for i in sorted(set(pick.tolist()))]
    else:
        selected_shards = parquet_files
    parquet_path = selected_shards[0]

    torch.manual_seed(seed)
    ds = LeRobotV3ChunkDataset(selected_shards, chunk_size=chunk_size)
    n_ds = len(ds)
    split_i = max(1, int(0.8 * n_ds)) if n_ds >= 5 else n_ds
    train_subset = torch.utils.data.Subset(ds, list(range(split_i)))
    val_subset = torch.utils.data.Subset(ds, list(range(split_i, n_ds))) if split_i < n_ds else train_subset
    loader = DataLoader(train_subset, batch_size=min(batch_size, len(train_subset)), shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=min(batch_size, len(val_subset)), shuffle=False)

    obs_dim = ds.obs_norm.shape[1]
    action_dim = ds.act_norm.shape[1]
    model = ActionChunkPolicyNet(obs_dim=obs_dim, action_dim=action_dim, chunk_size=chunk_size, hidden_dim=128)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()

    def _eval_val() -> tuple[float, float]:
        model.eval()
        vl, sq, cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for xo, ya in val_loader:
                pr = model(xo)
                vl += float(criterion(pr, ya).item())
                sq += float(torch.mean((pr - ya) ** 2).item())
                cnt += 1
        return vl / max(cnt, 1), float(np.sqrt(sq / max(cnt, 1)))

    val_init_loss, _ = _eval_val()
    epoch_losses: list[float] = []
    model.train()
    for _ in range(epochs):
        total_loss = 0.0
        steps = 0
        for obs_b, act_b in loader:
            optimizer.zero_grad()
            pred = model(obs_b)
            loss = criterion(pred, act_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        epoch_losses.append(round(total_loss / max(steps, 1), 6))

    val_final_loss, val_rmse = _eval_val()
    val_drop_pct = round(((val_init_loss - val_final_loss) / max(val_init_loss, 1e-8)) * 100.0, 2)
    model.eval()
    with torch.no_grad():
        sample_obs, _ = ds[0]
        sample_pred = model(sample_obs.unsqueeze(0))
        finite_pred = bool(torch.isfinite(sample_pred).all().item())

    return {
        "val_initial_loss": round(val_init_loss, 6),
        "val_final_loss": round(val_final_loss, 6),
        "val_loss_drop_pct": val_drop_pct,
        "val_chunk_rmse": round(val_rmse, 6),
        "train_samples": len(train_subset),
        "val_samples": len(val_subset),
        "parquet": str(parquet_path),
        "samples": len(ds),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "chunk_size": chunk_size,
        "initial_loss": epoch_losses[0],
        "final_loss": epoch_losses[-1],
        "relative_loss_drop_pct": round(
            ((epoch_losses[0] - epoch_losses[-1]) / max(epoch_losses[0], 1e-8)) * 100.0, 2
        ),
        "loss_decreased": bool(epoch_losses[-1] < epoch_losses[0]),
        "train_loss_decreased": bool(epoch_losses[-1] < epoch_losses[0]),
        "val_loss_decreased": bool(val_final_loss < val_init_loss),
        "non_trivial_learning": bool(
            ((epoch_losses[0] - epoch_losses[-1]) / max(epoch_losses[0], 1e-8)) >= 0.05
        ),
        "val_non_trivial_learning": bool(val_drop_pct >= 5.0),
        "finite_predictions": finite_pred,
        "epoch_losses": epoch_losses,
    }
