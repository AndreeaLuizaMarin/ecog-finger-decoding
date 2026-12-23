"""Pretraining of one recurrent core on several patients, before fine-tuning on each.

Electrode grids differ between patients, so each has its own input and output layers around the shared LSTM.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .models.recurrent import LSTMDecoder


def _shared_core(xs: dict[int, np.ndarray], hidden: int) -> dict[int, LSTMDecoder]:
    """One decoder per patient, all with the same LSTM."""
    decoders = {s: LSTMDecoder(x.shape[1], hidden=hidden) for s, x in xs.items()}
    core = next(iter(decoders.values())).rnn
    for dec in decoders.values():
        dec.rnn = core
    return decoders


def _parameters(*modules: nn.Module) -> list[nn.Parameter]:
    """Every parameter once, although the decoders share their LSTM."""
    return list({id(p): p for m in modules for p in m.parameters()}.values())


def _separate(decoders: dict[int, LSTMDecoder]) -> dict[int, LSTMDecoder]:
    """Give every patient its own copy of the LSTM; copying the whole dict at once would keep it shared."""
    return {s: copy.deepcopy(dec) for s, dec in decoders.items()}


def info_nce_time(
    emb: torch.Tensor, gen: torch.Generator, n_anchors: int = 32, max_offset: int = 5, temperature: float = 0.1
) -> torch.Tensor:
    """InfoNCE on L2-normalised embeddings (batch, time, dim): a step and another 1 to ``max_offset`` steps later form a
    pair, and the pairs of the other steps and windows are the negatives."""
    b, length, _ = emb.shape
    t = torch.randint(0, length - max_offset, (b, n_anchors), generator=gen)
    offset = torch.randint(1, max_offset + 1, (b, n_anchors), generator=gen)
    rows = torch.arange(b)[:, None]
    anchors = emb[rows, t].reshape(b * n_anchors, -1)
    positives = emb[rows, t + offset].reshape(b * n_anchors, -1)
    logits = anchors @ positives.T / temperature
    return F.cross_entropy(logits, torch.arange(len(logits)))


def pretrain_contrastive(
    xs: dict[int, np.ndarray],
    fit_rows: dict[int, slice],
    seed: int = 0,
    steps: int = 600,
    seq_len: int = 128,
    batch_size: int = 16,
    hidden: int = 128,
) -> dict[int, LSTMDecoder]:
    """Pretrain without labels: states 40 to 200 ms apart should be close, others far apart."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    decoders = _shared_core(xs, hidden)
    head = nn.Sequential(nn.Linear(hidden, 64), nn.GELU(), nn.Linear(64, 32))
    params = _parameters(*decoders.values(), head)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    xt = {s: torch.from_numpy(x) for s, x in xs.items()}
    offsets = np.arange(seq_len)
    for _ in range(steps):
        loss = 0.0
        for s, dec in decoders.items():
            dec.train()
            starts = rng.integers(fit_rows[s].start, fit_rows[s].stop - seq_len, size=batch_size)
            h, _ = dec.rnn(dec.inp(xt[s][torch.from_numpy(starts[:, None] + offsets)]))
            loss = loss + info_nce_time(F.normalize(head(h), dim=-1), gen)
        opt.zero_grad()
        (loss / len(decoders)).backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return _separate(decoders)


def pretrain_supervised(
    xs: dict[int, np.ndarray],
    ys: dict[int, np.ndarray],
    fit_rows: dict[int, slice],
    seed: int = 0,
    steps: int = 600,
    seq_len: int = 256,
    burn_in: int = 50,
    batch_size: int = 16,
    hidden: int = 128,
) -> dict[int, LSTMDecoder]:
    """Pretrain with every patient's labels."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    decoders = _shared_core(xs, hidden)
    params = _parameters(*decoders.values())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    xt = {s: torch.from_numpy(x) for s, x in xs.items()}
    yt = {s: torch.from_numpy(y) for s, y in ys.items()}
    offsets = np.arange(seq_len)
    for _ in range(steps):
        loss = 0.0
        for s, dec in decoders.items():
            dec.train()
            starts = rng.integers(fit_rows[s].start, fit_rows[s].stop - seq_len, size=batch_size)
            idx = torch.from_numpy(starts[:, None] + offsets)
            loss = loss + F.mse_loss(dec(xt[s][idx])[:, burn_in:], yt[s][idx][:, burn_in:])
        opt.zero_grad()
        (loss / len(decoders)).backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return _separate(decoders)
