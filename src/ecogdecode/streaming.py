"""The pipeline run chunk by chunk, as it would run next to an implant."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from scipy import signal

from .config import DEFAULT_FEATURES, FeatureConfig
from .export import export_onnx, onnx_session
from .features import Standardiser, band_filters, mask_artefact_channels, notch_filters, rereference
from .models import (
    LSTMDecoder,
    LSTMStep,
    POSSMDecoder,
    POSSMStep,
    S4DDecoder,
    S4DStep,
    StateGatedDecoder,
    StateGatedStep,
)

STEPS = {  # decoder: its single-step form and the names of its state tensors
    LSTMDecoder: (LSTMStep, ("h", "c")),
    S4DDecoder: (S4DStep, ("state",)),
    StateGatedDecoder: (StateGatedStep, ("zg", "ze")),
    POSSMDecoder: (POSSMStep, ("h",)),
}


class StreamingFeatureExtractor:
    """``features.extract_features`` one step at a time; filter states and windows are carried between calls."""

    def __init__(self, n_channels: int, cfg: FeatureConfig = DEFAULT_FEATURES):
        self.cfg = cfg
        self.window = int(round(cfg.window_ms * cfg.fs / 1000))
        self.notches = [[b, a, np.zeros((max(len(a), len(b)) - 1, n_channels))] for b, a in notch_filters(cfg)]
        self.bands = [[sos, np.zeros((sos.shape[0], 2, n_channels))] for sos in band_filters(cfg)]
        self.buf_x = np.zeros((self.window, n_channels))
        self.buf_p = np.zeros((len(self.bands), self.window, n_channels))
        self.n_seen = 0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        """Take ``hop`` new samples (hop, electrodes) and return one feature vector."""
        x = rereference(chunk.astype(np.float64), self.cfg.reference)
        for notch in self.notches:
            x, notch[2] = signal.lfilter(notch[0], notch[1], x, axis=0, zi=notch[2])
        n = len(x)
        self.buf_x = np.concatenate([self.buf_x[n:], x])
        for i, band in enumerate(self.bands):
            y, band[1] = signal.sosfilt(band[0], x, axis=0, zi=band[1])
            self.buf_p[i] = np.concatenate([self.buf_p[i][n:], y * y])
        self.n_seen += n
        valid = min(self.n_seen, self.window)
        feats = [self.buf_x[-valid:].mean(axis=0)] if self.cfg.include_lmp else []
        feats += [np.log(p[-valid:].mean(axis=0) + 1e-12) for p in self.buf_p]
        return np.stack(feats, axis=-1).reshape(-1).astype(np.float32)


def single_step(model: torch.nn.Module) -> tuple[torch.nn.Module, tuple[torch.Tensor, ...], list[str], list[str]]:
    """A trained decoder's single-step form, its initial state, and the names of its state inputs and outputs."""
    if type(model) not in STEPS:
        raise TypeError(f"no single-step form for {type(model).__name__}")
    step_class, names = STEPS[type(model)]
    step = step_class(model)
    return step, step.initial_state(), list(names), [f"{n}_out" for n in names]


def replay_online(
    model: torch.nn.Module,
    x_batch: np.ndarray,
    x_scaler: Standardiser,
    ecog: np.ndarray,
    cfg: FeatureConfig,
    onnx_path: str | Path,
) -> dict:
    """Stream a recording through the exported decoder, compare with the batch output and time every step."""
    step, state, in_names, out_names = single_step(model.eval())
    inputs = (torch.zeros(1, x_batch.shape[1]), *state)
    path = export_onnx(step, inputs, ["x", *in_names], ["y", *out_names], onnx_path)
    session = onnx_session(path)
    extractor = StreamingFeatureExtractor(ecog.shape[1], cfg)
    feeds = {n: s.numpy() for n, s in zip(in_names, state)}
    outputs, ms = [], []
    for start in range(0, len(ecog) - cfg.hop + 1, cfg.hop):
        t0 = time.perf_counter()
        x = x_scaler.transform(extractor.process(ecog[start : start + cfg.hop]))
        x, _ = mask_artefact_channels(x, cfg.n_per_channel, cfg.artefact_z)
        y, *new = session.run(None, {"x": x[None], **feeds})
        ms.append((time.perf_counter() - t0) * 1e3)
        outputs.append(y[0])
        feeds = dict(zip(in_names, new))
    with torch.no_grad():
        batch = model(torch.from_numpy(x_batch)[None])[0].numpy()
    ms = np.asarray(ms[100:])  # the first steps include start-up costs
    return {
        "onnx_file": path.name,
        "max_abs_diff_vs_offline": float(np.abs(np.asarray(outputs) - batch).max()),
        "median_ms": float(np.median(ms)),
        "p99_ms": float(np.percentile(ms, 99)),
        "max_ms": float(ms.max()),
        "n_steps": int(ms.size),
    }
