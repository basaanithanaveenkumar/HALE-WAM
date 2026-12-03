"""Learned embedding of a diffusion / flow timestep (DiT style)."""

from __future__ import annotations

import math

import torch
from torch import nn


class ScalarTimestepEmbedder(nn.Module):
    """Sinusoidal features of ``t`` followed by a two-layer MLP.

    Args:
        hidden_size: output width.
        frequency_embedding_size: width of the sinusoidal features.
    """

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )

    @staticmethod
    def sinusoidal_features(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
        """``t [B]`` -> ``[B, dim]`` cosine then sine features (zero-padded when ``dim`` is odd)."""
        half = dim // 2
        steps = torch.arange(0, half, dtype=torch.float32, device=t.device)  # [half]
        frequency = torch.exp(-math.log(max_period) * steps / max(half - 1, 1))  # [half]
        angles = t.float().reshape(-1, 1) * frequency.reshape(1, -1)  # [B, half]
        features = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)  # [B, 2*half]
        if dim % 2:
            features = torch.cat([features, torch.zeros_like(features[:, :1])], dim=-1)  # [B, dim]
        return features

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """``t [B]`` (or ``[B, 1]``) -> ``[B, hidden_size]``."""
        if t.dim() > 1:
            t = t.reshape(t.size(0))  # [B]
        features = self.sinusoidal_features(t, self.frequency_embedding_size)  # [B, F]
        return self.mlp(features)  # [B, hidden_size]
