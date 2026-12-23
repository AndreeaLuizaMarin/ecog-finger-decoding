"""FingerFlex (Lomtev et al., 2023), re-implemented: wavelet power into a convolutional encoder-decoder.

It follows the paper (arXiv:2211.01960) and the authors' notebooks (https://github.com/Irautak/FingerFlex). They carry
no licence, so no code was copied. The functions take an ``offline`` or ``causal`` flag:

* offline, as published: statistics of the whole recording, zero-phase filters, centred wavelets, symmetric
  convolutions, linear upsampling, and ECoG paired with the fingers 200 ms later;
* causal, approach 14: training statistics, forward-only filters, wavelets delayed by half their length, left-padded
  convolutions and upsampling that holds the last value. The 200 ms shift is dropped, because a causal decoder that kept
  it would ignore the latest 200 ms of signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from scipy import interpolate, signal
from torch import nn

from .config import FS

DECIM = 10  # wavelet power is kept every 10 ms (100 Hz)
FREQS = np.logspace(np.log10(40), np.log10(300), 40)
N_CYCLES = 7.0
NOTCH = tuple(50.0 * k for k in range(1, 10))  # 50 Hz as published, although US mains run at 60 Hz
SHIFT_OFFLINE = 20  # samples at 100 Hz (200 ms)


@dataclass(frozen=True)
class FingerFlexConfig:
    """Training settings of the published notebook."""

    window: int = 256  # 2.56 s; every start offset is a training window
    batch_size: int = 128
    lr: float = 8.42e-5
    weight_decay: float = 1e-6
    max_epochs: int = 20
    dropout: float = 0.1
    seed: int = 0
    patience: int = 5  # epochs without improvement before a run that chooses its epoch stops (not in the notebook)


def morlet_wavelets(freqs: np.ndarray = FREQS, fs: int = FS, n_cycles: float = N_CYCLES) -> list[np.ndarray]:
    """Complex Morlet wavelets as MNE defines them, cut at 5 SD of their envelope."""
    out = []
    for f in freqs:
        sigma_t = n_cycles / (2.0 * np.pi * f)
        t = np.arange(0.0, 5.0 * sigma_t, 1.0 / fs)
        t = np.r_[-t[::-1], t[1:]]
        w = np.exp(2j * np.pi * f * t) * np.exp(-(t**2) / (2.0 * sigma_t**2))
        out.append((w / (np.sqrt(0.5) * np.linalg.norm(w))).astype(np.complex64))
    return out


def wavelet_power(x: np.ndarray, offline: bool, decim: int = DECIM) -> np.ndarray:
    """Morlet power of ``x`` (samples, electrodes) every ``decim`` samples: (steps, electrodes, frequencies)."""
    n = x.shape[0]
    keep = np.arange(0, n, decim)
    xc = x.T.astype(np.float32)
    out = np.empty((len(keep), x.shape[1], len(FREQS)), dtype=np.float32)
    for j, w in enumerate(morlet_wavelets()):
        full = signal.oaconvolve(xc, w[None, :], mode="full", axes=1)
        start = (len(w) - 1) // 2 if offline else 0  # centred, or ending at the current sample
        out[:, :, j] = (np.abs(full[:, start : start + n][:, keep]) ** 2).T
    return out


def _zero_phase_fir(x: np.ndarray, numtaps: int, cutoff: list[float], pass_zero: bool) -> np.ndarray:
    h = signal.firwin(numtaps, cutoff, pass_zero=pass_zero, window="hamming", fs=FS)
    return signal.oaconvolve(x, h[:, None], mode="same", axes=0)


def preprocess(ecog: np.ndarray, offline: bool, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """z-score, median reference, band-pass 40-300 Hz and notches at the 50 Hz harmonics."""
    x = (ecog.astype(np.float64) - mean) / std
    x = x - np.median(x, axis=1, keepdims=True)
    if offline:  # the filters MNE designs for these settings
        x = _zero_phase_fir(x, 331, [35.0, 337.5], pass_zero=False)
        return _zero_phase_fir(x, 6601, [e for f in NOTCH for e in (f - f / 400, f + f / 400)], pass_zero=True)
    x = signal.sosfilt(signal.butter(4, [40.0, 300.0], btype="bandpass", fs=FS, output="sos"), x, axis=0)
    for f in NOTCH:
        b, a = signal.iirnotch(f, Q=30.0, fs=FS)
        x = signal.lfilter(b, a, x, axis=0)
    return x


def recording_features(ecog: np.ndarray, offline: bool, stats_end: int | None = None) -> np.ndarray:
    """Wavelet power of a recording, (samples // 10, electrodes * 40), all frequencies of electrode 0 first.

    The recording is normalised with the statistics of its first ``stats_end`` samples (all of them by default).
    """
    ref = ecog[:stats_end]
    p = wavelet_power(preprocess(ecog, offline, ref.mean(0), ref.std(0)), offline)
    return p.reshape(len(p), -1)


class RobustScaler:
    """Scaling by the median and the 10th to 90th percentile range, expressed in SDs of a normal distribution."""

    def fit(self, x: np.ndarray) -> RobustScaler:
        lo, med, hi = np.percentile(x, [10, 50, 90], axis=0)
        self.center_ = med
        self.scale_ = (hi - lo) / (2 * 1.2815515655446004) + 1e-12
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.center_) / self.scale_).astype(np.float32)


def glove_100hz(flex_1khz: np.ndarray) -> np.ndarray:
    """The 25 Hz glove samples (every 40th of the 1 kHz series), interpolated to 100 Hz with cubic splines."""
    knots = flex_1khz[::40]
    t = np.arange(len(knots)) * 4
    grid = np.minimum(np.arange(len(flex_1khz) // DECIM), t[-1])
    return interpolate.interp1d(t, knots, kind="cubic", axis=0)(grid).astype(np.float32)


class _Block(nn.Module):
    """Convolution, LayerNorm over channels, GELU, dropout and max-pooling."""

    def __init__(self, c_in: int, c_out: int, k: int, pool: int, causal: bool, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, bias=False, padding=0 if causal else "same")
        self.norm = nn.LayerNorm(c_out)
        self.drop = nn.Dropout(dropout)
        self.k, self.pool, self.causal = k, pool, causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, channels, time)
        if self.causal:
            x = F.pad(x, (self.k - 1, 0))
        x = self.drop(F.gelu(self.norm(self.conv(x).transpose(1, 2)).transpose(1, 2)))
        return F.max_pool1d(x, self.pool, self.pool) if self.pool > 1 else x


def _up(x: torch.Tensor, causal: bool) -> torch.Tensor:
    """Double the time resolution: linearly, or by holding the last coarse sample whose pooling window has ended."""
    if not causal:
        return F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
    return F.pad(x.repeat_interleave(2, dim=-1), (1, 0))[..., :-1]


class _Reduce(nn.Module):
    """The first block, Conv1d(n_inputs, 32, 3) on time-major input. One matrix product per step followed by a
    shift-and-add gives the same output as the convolution and is about three times faster on a CPU."""

    def __init__(self, n_inputs: int, c_out: int, causal: bool, dropout: float, k: int = 3):
        super().__init__()
        self.proj = nn.Linear(n_inputs, k * c_out, bias=False)
        self.norm = nn.LayerNorm(c_out)
        self.drop = nn.Dropout(dropout)
        self.k, self.c_out, self.causal = k, c_out, causal

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, time, n_inputs) -> (batch, c_out, time)
        z = self.proj(x).unflatten(-1, (self.k, self.c_out))
        n = z.shape[1]
        left = self.k - 1 if self.causal else (self.k - 1) // 2
        z = F.pad(z, (0, 0, 0, 0, left, self.k - 1 - left))
        out = sum(z[:, j : j + n, j] for j in range(self.k))
        return self.drop(F.gelu(self.norm(out))).transpose(1, 2)


class FingerFlexNet(nn.Module):
    """The published encoder-decoder: five stages of pooling and upsampling with skip connections.

    Input (batch, time, electrodes * 40) with time a multiple of 32, output (batch, 5, time).
    """

    CHANNELS = (32, 32, 64, 64, 128, 128)
    KERNELS = (7, 7, 5, 5, 5)

    def __init__(self, n_inputs: int, n_outputs: int = 5, causal: bool = True, dropout: float = 0.1):
        super().__init__()
        c, k = self.CHANNELS, self.KERNELS
        self.causal = causal
        self.reduce = _Reduce(n_inputs, c[0], causal, dropout)
        self.down = nn.ModuleList(_Block(c[i], c[i + 1], k[i], 2, causal, dropout) for i in range(5))
        self.up = nn.ModuleList(  # all but the deepest block also read the skip connection
            _Block(c[5] if i == 4 else 2 * c[i + 1], c[i], k[i], 1, causal, dropout) for i in reversed(range(5))
        )
        self.head = nn.Conv1d(2 * c[0], n_outputs, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.reduce(x)
        skips = []
        for block in self.down:
            skips.append(h)
            h = block(h)
        for block in self.up:
            h = torch.cat([_up(block(h), self.causal), skips.pop()], dim=1)
        return self.head(h)


def _loss(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Half the mean squared error plus half the cosine distance over time."""
    cos = F.cosine_similarity(pred, true, dim=-1, eps=1e-8).mean()
    return 0.5 * F.mse_loss(pred, true) + 0.5 * (1.0 - cos)


@torch.no_grad()
def predict(model: FingerFlexNet, x: np.ndarray) -> np.ndarray:
    """Run the network over a whole recording (time, features), zero-padded at the end to a multiple of 32."""
    model.eval()
    n = len(x)
    xt = torch.from_numpy(np.ascontiguousarray(np.pad(x, ((0, (-n) % 32), (0, 0)))))[None]
    return model(xt)[0, :, :n].T.numpy()


def train(
    model: FingerFlexNet, x: np.ndarray, y: np.ndarray, rows: slice, cfg: FingerFlexConfig, epochs: int, on_epoch=None
) -> list[dict]:
    """Train on every window inside ``rows`` and return one record per epoch.

    ``x`` and ``y`` are aligned at 100 Hz. ``on_epoch(epoch, model)`` may return values to record; ``"stop": True`` ends
    the training.
    """
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    xt, yt = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
    starts = np.arange(rows.start, rows.stop - cfg.window)
    offsets = torch.arange(cfg.window)
    history = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(starts)
        losses = []
        for b in range(0, len(order), cfg.batch_size):
            idx = torch.from_numpy(order[b : b + cfg.batch_size])[:, None] + offsets
            loss = _loss(model(xt[idx]), yt[idx].transpose(1, 2))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        record = {"epoch": epoch, "train_loss": float(np.mean(losses))}
        if on_epoch is not None:
            record.update(on_epoch(epoch, model))
        history.append(record)
        if record.pop("stop", False):
            break
    return history


def notebook_metric(pred: np.ndarray, true: np.ndarray) -> float:
    """The notebook's score: mean Pearson r over all five fingers at 100 Hz."""
    return float(np.mean([np.corrcoef(pred[:, f], true[:, f])[0, 1] for f in range(5)]))
