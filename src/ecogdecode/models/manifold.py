"""Manifold-gated decoder: the position of the brain state on a low-dimensional manifold decides which read-out of a
shared LSTM to trust."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torch import nn

from .gated import LeakyIntegrator, principal_axes


class PCAManifold(nn.Module):
    """Projection on the leading principal axes of the training features."""

    def __init__(self, components: np.ndarray):
        super().__init__()
        self.register_buffer("P", torch.as_tensor(components, dtype=torch.float32))

    @property
    def dim(self) -> int:
        return self.P.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.P.T

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> PCAManifold:
        self.P.copy_(torch.as_tensor(principal_axes(x, self.dim)))
        return self


class ContrastiveManifold(nn.Module):
    """A causal encoder onto the unit sphere, trained as CEBRA-behaviour (Schneider et al., 2023): brain states recorded
    at similar finger postures are pulled together and the others pushed apart."""

    def __init__(
        self,
        n_features: int,
        dim: int = 8,
        hidden: int = 64,
        steps: int = 800,
        window: int = 64,
        batch_size: int = 128,
        temperature: float = 0.1,
        posture_noise: float = 0.1,
    ):
        super().__init__()
        self.inp = nn.Linear(n_features, hidden)
        self.li = LeakyIntegrator(hidden)
        self.out = nn.Linear(hidden, dim)
        self.steps, self.window, self.batch_size = steps, window, batch_size
        self.temperature, self.posture_noise = temperature, posture_noise

    @property
    def dim(self) -> int:
        return self.out.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.out(F.gelu(self.li(F.gelu(self.inp(x))))), dim=-1)

    def fit(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> ContrastiveManifold:
        """Train on contiguous features ``x`` and flexion ``y``.

        The positive of a step is the step whose posture is closest to its own plus noise; the other positives of the
        batch are the negatives. Each step is embedded from the ``window`` steps that end at it.
        """
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        candidates = np.arange(self.window - 1, len(x))
        tree = cKDTree(y[candidates])
        xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        offsets = torch.arange(-self.window + 1, 1)
        opt = torch.optim.AdamW(self.parameters(), lr=1e-3, weight_decay=1e-2)
        self.train()
        for _ in range(self.steps):
            anchors = rng.choice(candidates, size=self.batch_size)
            target = y[anchors] + rng.normal(0, self.posture_noise, size=(len(anchors), y.shape[1]))
            positives = candidates[tree.query(target)[1]]
            ends = torch.from_numpy(np.concatenate([anchors, positives]))
            emb = self(xt[ends[:, None] + offsets])[:, -1]
            logits = emb[: len(anchors)] @ emb[len(anchors) :].T / self.temperature
            loss = F.cross_entropy(logits, torch.arange(len(anchors)))
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.eval()
        return self


class ManifoldGatedDecoder(nn.Module):
    """A gate on the manifold weights ``n_experts`` linear read-outs of one LSTM. The manifold is fitted first and then
    kept fixed."""

    def __init__(
        self,
        manifold: nn.Module,
        n_features: int,
        n_outputs: int = 5,
        n_experts: int = 6,
        d_gate: int = 32,
        d_rnn: int = 128,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.manifold = manifold.requires_grad_(False)
        self.gate_in = nn.Linear(manifold.dim, d_gate)
        self.gate_li = LeakyIntegrator(d_gate)
        self.gate_out = nn.Linear(d_gate, n_experts)
        self.expert_in = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_features, d_rnn), nn.GELU())
        self.expert_rnn = nn.LSTM(d_rnn, d_rnn, batch_first=True)
        self.experts = nn.Linear(d_rnn, n_experts * n_outputs)
        self.n_experts, self.n_outputs = n_experts, n_outputs

    def gates(self, x: torch.Tensor) -> torch.Tensor:
        """The weight of each read-out at each step."""
        return torch.softmax(self.gate_out(F.gelu(self.gate_li(self.gate_in(self.manifold(x))))), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.expert_rnn(self.expert_in(x))
        experts = self.experts(h).unflatten(-1, (self.n_experts, self.n_outputs))
        return (self.gates(x)[..., None] * experts).sum(-2)

    def refit_to(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> None:
        """Re-estimate the manifold on the whole training segment."""
        self.manifold.requires_grad_(True).fit(x, y, seed=seed).requires_grad_(False)


def build_manifold_gated(
    kind: str, x_fit: np.ndarray, y_fit: np.ndarray, dim: int = 8, seed: int = 0
) -> ManifoldGatedDecoder:
    """Fit a "pca" or "contrastive" manifold on the training rows and build the decoder on it."""
    if kind == "pca":
        manifold = PCAManifold(principal_axes(x_fit, dim))
    else:
        manifold = ContrastiveManifold(x_fit.shape[1], dim).fit(x_fit, y_fit, seed=seed)
    return ManifoldGatedDecoder(manifold, x_fit.shape[1])
