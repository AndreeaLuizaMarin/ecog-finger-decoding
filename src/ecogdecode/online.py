"""A trained decoder as it would run next to an implant: raw ECoG in, finger flexion out.

decoder = OnlineDecoder.fit(train_ecog, train_flex, approach="lstm", n_electrodes=32)
decoder.reset()
for chunk in stream:               # 40 new samples (40 ms) x electrodes
    flexion = decoder.step(chunk)  # five finger values, in glove units
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .approaches import RunResult, run_network
from .config import DEFAULT_FEATURES, DEFAULT_PROTOCOL, FeatureConfig, Protocol, TrainConfig
from .data import SubjectData
from .export import export_onnx, onnx_session
from .features import Standardiser, mask_artefact_channels
from .pipeline import Prepared, prepare
from .streaming import StreamingFeatureExtractor, single_step


class OnlineDecoder:
    """Runs a trained network step by step. The network needs a single-step form (``streaming.STEPS``)."""

    def __init__(
        self,
        model: torch.nn.Module,
        x_scaler: Standardiser,
        y_scaler: Standardiser,
        n_channels: int,
        electrodes: list[int] | None = None,
        smooth_ms: float = 0.0,
        cfg: FeatureConfig = DEFAULT_FEATURES,
    ):
        self.model = model.eval()
        self.step_module, self.state0, self.in_names, self.out_names = single_step(self.model)
        self.x_scaler, self.y_scaler = x_scaler, y_scaler
        self.n_channels, self.cfg, self.smooth_ms = n_channels, cfg, smooth_ms
        self.electrodes = list(range(n_channels)) if electrodes is None else [int(e) for e in electrodes]
        npc = cfg.n_per_channel
        self.columns = (np.asarray(self.electrodes)[:, None] * npc + np.arange(npc)).ravel()
        self.session = None
        self.reset()

    @classmethod
    def from_run(cls, run: RunResult, prep: Prepared, n_channels: int) -> OnlineDecoder:
        """Package a network trained by ``approaches.run_network``."""
        return cls(
            run.model,
            run.x_scaler,
            Standardiser().fit(prep.y[prep.train_rows]),
            n_channels,
            run.selected.get("electrodes"),
            run.selected.get("smooth_ms", 0.0),
            prep.cfg,
        )

    @classmethod
    def fit(
        cls,
        train_ecog: np.ndarray,
        train_flex: np.ndarray,
        approach: str = "lstm",
        n_electrodes: int | None = None,
        seed: int = 0,
        protocol: Protocol = DEFAULT_PROTOCOL,
        train_cfg: TrainConfig | None = None,
    ) -> OnlineDecoder:
        """Train on raw ECoG and flexion at 1 kHz: choices on the last 20 %, then a refit on everything.
        ``n_electrodes`` keeps the electrodes most related to movement."""
        train_ecog = np.asarray(train_ecog, dtype=np.float32)
        data = SubjectData(0, train_ecog, np.asarray(train_flex, dtype=np.float32), train_ecog[:0], None)
        prep = prepare(data, protocol=protocol)
        run = run_network(prep, approach, seed, protocol, train_cfg=train_cfg, electrodes=n_electrodes)
        return cls.from_run(run, prep, train_ecog.shape[1])

    def reset(self) -> None:
        """Start a new stream."""
        self.features = StreamingFeatureExtractor(self.n_channels, self.cfg)
        self.state = [s.clone() for s in self.state0]
        self.smoothed = None

    def step(self, chunk: np.ndarray) -> np.ndarray:
        """Take ``cfg.hop`` new raw samples (hop, electrodes) and return the five finger values for this moment."""
        x = self.x_scaler.transform(self.features.process(np.asarray(chunk))[self.columns])
        x, _ = mask_artefact_channels(x, self.cfg.n_per_channel, self.cfg.artefact_z)
        if self.session is None:
            with torch.no_grad():
                y, *self.state = self.step_module(torch.from_numpy(x)[None], *self.state)
            y = y[0].numpy()
        else:
            feeds = {n: np.asarray(s) for n, s in zip(self.in_names, self.state)}
            y, *self.state = self.session.run(None, {"x": x[None], **feeds})
            y = y[0]
        if self.smooth_ms > 0:
            a = 1.0 - np.exp(-self.cfg.hop / self.smooth_ms)
            self.smoothed = y if self.smoothed is None else self.smoothed + a * (y - self.smoothed)
            y = self.smoothed
        return self.y_scaler.inverse_transform(y)

    def decode(self, ecog: np.ndarray) -> np.ndarray:
        """Stream a whole recording from a fresh state."""
        self.reset()
        hop = self.cfg.hop
        return np.stack([self.step(ecog[i : i + hop]) for i in range(0, len(ecog) - hop + 1, hop)])

    def export_onnx(self, path: str | Path) -> Path:
        """Export one step of the network: features and state in, five outputs and the next state out."""
        inputs = (torch.zeros(1, len(self.columns)), *self.state0)
        return export_onnx(self.step_module, inputs, ["x", *self.in_names], ["y", *self.out_names], path)

    def use_onnx(self, path: str | Path, threads: int = 1) -> OnlineDecoder:
        """Export to ``path`` and run every following step through ONNX Runtime."""
        self.session = onnx_session(self.export_onnx(path), threads=threads)
        return self
