"""Gated decoders: a gate reads the state of the brain and weights several linear experts.

Both pathways use leaky integrators, the membrane equation of a leaky neuron, as neuromorphic hardware does.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SLOW = (0, 1, 2)  # local motor potential, mu and beta power; the other features are high gamma


def principal_axes(x: np.ndarray, k: int) -> np.ndarray:
    """The leading ``k`` principal axes of ``x``, one per row."""
    _, _, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    return vt[:k].astype(np.float32)


def feature_columns(n_channels: int, n_per_channel: int, features) -> list[int]:
    """Columns of the given features of every electrode."""
    return [c * n_per_channel + j for c in range(n_channels) for j in features]


class LeakyIntegrator(nn.Module):
    """z_t = a z_{t-1} + (1 - a) u_t with one learned decay per unit, trained as a causal FFT convolution."""

    def __init__(self, dim: int, min_steps: float = 1.0, max_steps: float = 25.0):
        super().__init__()
        tau = torch.exp(torch.linspace(math.log(min_steps), math.log(max_steps), dim))
        a = torch.exp(-1.0 / tau)
        self.logit_a = nn.Parameter(torch.log(a / (1 - a)))

    @property
    def decay(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_a)

    def forward(self, u: torch.Tensor) -> torch.Tensor:  # (batch, time, dim)
        length = u.shape[1]
        a = self.decay[:, None]
        k = (1 - a) * a ** torch.arange(length, device=u.device)
        n = 2 * length
        y = torch.fft.irfft(torch.fft.rfft(u.transpose(1, 2), n=n) * torch.fft.rfft(k, n=n), n=n)[..., :length]
        return y.transpose(1, 2)

    def step(self, z: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        a = self.decay
        return a * z + (1 - a) * u


class StateGatedDecoder(nn.Module):
    """The gate reads the slow, LFP-like features and the experts read high gamma. With ``gate_features="all"`` the gate
    reads every feature, an ablation of the idea that the slow state tells which expert to trust."""

    def __init__(
        self,
        n_features: int,
        n_per_channel: int,
        n_outputs: int = 5,
        n_experts: int = 6,
        d_gate: int = 32,
        d_latent: int = 64,
        gate_features: str = "slow",
        dropout: float = 0.2,
    ):
        super().__init__()
        n_channels = n_features // n_per_channel
        fast = [j for j in range(n_per_channel) if j not in SLOW]
        gate = SLOW if gate_features == "slow" else range(n_per_channel)
        self.register_buffer("gate_idx", torch.tensor(feature_columns(n_channels, n_per_channel, gate)))
        self.register_buffer("fast_idx", torch.tensor(feature_columns(n_channels, n_per_channel, fast)))
        self.gate_in = nn.Sequential(nn.Dropout(dropout), nn.Linear(len(self.gate_idx), d_gate))
        self.gate_li = LeakyIntegrator(d_gate)
        self.gate_out = nn.Linear(d_gate, n_experts)
        self.expert_in = nn.Sequential(nn.Dropout(dropout), nn.Linear(len(self.fast_idx), d_latent))
        self.expert_li = LeakyIntegrator(d_latent)
        self.experts = nn.Linear(d_latent, n_experts * n_outputs)
        self.n_experts, self.n_outputs = n_experts, n_outputs

    def gates(self, x: torch.Tensor) -> torch.Tensor:
        """The weight of each expert at each step."""
        g = self.gate_li(self.gate_in(x[..., self.gate_idx]))
        return torch.softmax(self.gate_out(F.gelu(g)), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.expert_li(self.expert_in(x[..., self.fast_idx]))
        experts = self.experts(F.gelu(z)).unflatten(-1, (self.n_experts, self.n_outputs))
        return (self.gates(x)[..., None] * experts).sum(-2)


class StateGatedStep(nn.Module):
    """One step of a trained StateGatedDecoder; its state holds the gate's and the experts' integrators."""

    def __init__(self, model: StateGatedDecoder):
        super().__init__()
        self.model = model.eval()

    def initial_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        return torch.zeros(1, m.gate_out.in_features), torch.zeros(1, m.experts.in_features)

    def forward(self, x: torch.Tensor, zg: torch.Tensor, ze: torch.Tensor):
        m = self.model
        zg = m.gate_li.step(zg, m.gate_in(x[:, m.gate_idx]))
        ze = m.expert_li.step(ze, m.expert_in(x[:, m.fast_idx]))
        gates = torch.softmax(m.gate_out(F.gelu(zg)), dim=-1)
        experts = m.experts(F.gelu(ze)).unflatten(-1, (m.n_experts, m.n_outputs))
        return (gates[..., None] * experts).sum(-2), zg, ze


class TransientGatedDecoder(nn.Module):
    """A state-gated decoder whose gate also reads the step-to-step change of high gamma.

    Dekleva et al. (2021) found that responses at the onset and offset of a grasp are larger and more reliable than the
    sustained response. The inputs are first projected on principal axes of the training data.
    """

    def __init__(
        self,
        slow_components: np.ndarray,
        fast_components: np.ndarray,
        slow_idx,
        fast_idx,
        n_outputs: int = 5,
        n_experts: int = 6,
        d_gate: int = 32,
        d_latent: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.register_buffer("slow_idx", torch.as_tensor(slow_idx))
        self.register_buffer("fast_idx", torch.as_tensor(fast_idx))
        self.register_buffer("P_slow", torch.as_tensor(slow_components, dtype=torch.float32))
        self.register_buffer("P_fast", torch.as_tensor(fast_components, dtype=torch.float32))
        k_s, k_f = self.P_slow.shape[0], self.P_fast.shape[0]
        self.gate_in = nn.Sequential(nn.Dropout(dropout), nn.Linear(k_s + k_f, d_gate))
        self.gate_li = LeakyIntegrator(d_gate)
        self.gate_out = nn.Linear(d_gate, n_experts)
        self.expert_in = nn.Sequential(nn.Dropout(dropout), nn.Linear(k_f, d_latent))
        self.expert_li = LeakyIntegrator(d_latent)
        self.experts = nn.Linear(d_latent, n_experts * n_outputs)
        self.n_experts, self.n_outputs = n_experts, n_outputs

    @classmethod
    def from_training_data(cls, x_fit: np.ndarray, n_per_channel: int, k: int = 16) -> TransientGatedDecoder:
        """Fit the principal axes on the training rows and build the network."""
        n_channels = x_fit.shape[1] // n_per_channel
        slow_idx = feature_columns(n_channels, n_per_channel, SLOW)
        fast_idx = feature_columns(n_channels, n_per_channel, [j for j in range(n_per_channel) if j not in SLOW])
        return cls(principal_axes(x_fit[:, slow_idx], k), principal_axes(x_fit[:, fast_idx], k), slow_idx, fast_idx)

    def refit_to(self, x: np.ndarray, y: np.ndarray, seed: int = 0) -> None:
        """Re-estimate the principal axes on the whole training segment."""
        k = self.P_slow.shape[0]
        self.P_slow.copy_(torch.as_tensor(principal_axes(x[:, self.slow_idx.numpy()], k)))
        self.P_fast.copy_(torch.as_tensor(principal_axes(x[:, self.fast_idx.numpy()], k)))

    def gates(self, x: torch.Tensor) -> torch.Tensor:
        """The weight of each expert at each step."""
        slow = x[..., self.slow_idx] @ self.P_slow.T
        fast = x[..., self.fast_idx] @ self.P_fast.T
        change = fast - F.pad(fast, (0, 0, 1, 0))[:, :-1]
        g = self.gate_li(self.gate_in(torch.cat([slow, change], dim=-1)))
        return torch.softmax(self.gate_out(F.gelu(g)), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.expert_li(self.expert_in(x[..., self.fast_idx] @ self.P_fast.T))
        experts = self.experts(F.gelu(z)).unflatten(-1, (self.n_experts, self.n_outputs))
        return (self.gates(x)[..., None] * experts).sum(-2)
