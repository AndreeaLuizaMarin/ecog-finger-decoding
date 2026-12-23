"""A decoder after POSSM (Ryoo et al., 2025), with electrodes in place of single units.

Every 40 ms each electrode becomes a token (a projection of its features plus a learned embedding), a few learned
queries attend to the tokens of that step, and a GRU carries the result forward in time.
"""

from __future__ import annotations

import torch
from torch import nn


class ElectrodeTokenizer(nn.Module):
    """Attends from ``n_latents`` learned queries to the electrode tokens of each step."""

    def __init__(
        self,
        n_channels: int,
        n_per_channel: int,
        d_model: int = 64,
        n_latents: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
        embedding_scale: float = 0.02,
    ):
        super().__init__()
        self.n_channels, self.n_per_channel = n_channels, n_per_channel
        self.value = nn.Linear(n_per_channel, d_model)  # shared by all electrodes
        self.electrode = nn.Parameter(embedding_scale * torch.randn(n_channels, d_model))
        self.latents = nn.Parameter(0.02 * torch.randn(n_latents, d_model))
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_tokens = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, time, features) -> (batch, time, n_latents * d_model)
        b, t, _ = x.shape
        tokens = self.value(x.reshape(b * t, self.n_channels, self.n_per_channel)) + self.electrode
        tokens = self.norm_tokens(self.drop(tokens))
        queries = self.latents.expand(b * t, -1, -1)
        out, _ = self.attn(queries, tokens, tokens, need_weights=False)
        return self.norm_out(out + queries).reshape(b, t, -1)


class POSSMDecoder(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_per_channel: int,
        n_outputs: int = 5,
        d_model: int = 64,
        n_latents: int = 4,
        hidden: int = 256,
        embedding_scale: float = 0.02,
    ):
        super().__init__()
        n_channels = n_features // n_per_channel
        self.tokenizer = ElectrodeTokenizer(
            n_channels, n_per_channel, d_model, n_latents, embedding_scale=embedding_scale
        )
        self.rnn = nn.GRU(n_latents * d_model, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.tokenizer(x))
        return self.out(h)


class POSSMStep(nn.Module):
    """One step of a trained POSSMDecoder, with the GRU state passed in and out."""

    def __init__(self, model: POSSMDecoder):
        super().__init__()
        self.model = model.eval()

    def initial_state(self) -> tuple[torch.Tensor]:
        return (torch.zeros(1, 1, self.model.rnn.hidden_size),)

    def forward(self, x: torch.Tensor, h: torch.Tensor):  # x (1, features); h (1, 1, hidden)
        out, h = self.model.rnn(self.model.tokenizer(x[:, None]), h)
        return self.model.out(out[:, 0]), h
