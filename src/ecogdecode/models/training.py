"""Training of the networks on random windows, with early stopping on the validation block."""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..config import TrainConfig
from ..evaluation import score


@torch.no_grad()
def predict_sequence(model: nn.Module, x: np.ndarray) -> np.ndarray:
    """Run a network over one continuous feature sequence (steps, features)."""
    model.eval()
    return model(torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None])[0].numpy()


def _augment(x: torch.Tensor, cfg: TrainConfig, n_per_channel: int) -> torch.Tensor:
    """Electrode dropout, a random offset per electrode and feature noise, drawn anew for every window."""
    per_electrode = (x.shape[0], 1, x.shape[-1] // n_per_channel)
    if cfg.channel_dropout > 0:
        keep = torch.rand(per_electrode) >= cfg.channel_dropout
        x = x * keep.repeat_interleave(n_per_channel, dim=-1)
    if cfg.gain_jitter > 0:
        shift = cfg.gain_jitter * torch.randn(per_electrode)
        x = x + shift.repeat_interleave(n_per_channel, dim=-1)
    if cfg.feature_noise > 0:
        x = x + cfg.feature_noise * torch.randn_like(x)
    return x


def train_sequence_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    fit_rows: slice,
    val_rows: slice | None,
    cfg: TrainConfig,
    n_per_channel: int,
    epochs: int | None = None,
) -> list[dict]:
    """Train on windows drawn from ``fit_rows`` and return one record per epoch.

    With ``val_rows``, the network runs over that block after every epoch, preceded by ``cfg.val_context`` warm-up
    steps; training stops early and the best weights are restored. Without, it trains for ``epochs`` epochs.
    """
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    offsets = np.arange(cfg.seq_len)
    history, best_score, best_state, best_epoch = [], -np.inf, None, 0
    for epoch in range(epochs if val_rows is None else cfg.max_epochs):
        model.train()
        starts = rng.integers(fit_rows.start, fit_rows.stop - cfg.seq_len, size=cfg.windows_per_epoch)
        losses = []
        for b in range(0, len(starts), cfg.batch_size):
            idx = torch.from_numpy(starts[b : b + cfg.batch_size, None] + offsets)
            pred = model(_augment(xt[idx], cfg, n_per_channel))
            loss = F.mse_loss(pred[:, cfg.burn_in :], yt[idx][:, cfg.burn_in :])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        history.append(record)
        if val_rows is None:
            continue
        start = max(val_rows.start - cfg.val_context, 0)
        val_pred = predict_sequence(model, x[start : val_rows.stop])[val_rows.start - start :]
        record["val_score"] = score(val_pred, y[val_rows])
        if record["val_score"] > best_score:
            best_score, best_state, best_epoch = record["val_score"], copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= cfg.patience:
            break
    if val_rows is not None:
        model.load_state_dict(best_state)
    return history
