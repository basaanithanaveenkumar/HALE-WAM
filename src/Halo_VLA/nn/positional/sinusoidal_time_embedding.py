"""Sinusoidal embedding of a continuous time ``t`` in ``[0, 1]``."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Log-spaced sine / cosine features of a scalar time.

    Args:
        embed_dim: output width.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        half = embed_dim // 2
        frequency = torch.exp(torch.arange(half, dtype=torch.float32) * -(math.log(10000.0) / half))  # [D/2]
        self.register_buffer("freq", frequency)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """``t [B]`` (or a scalar) -> ``[B, D]``."""
        if t.dim() == 0:
            t = t.unsqueeze(0)  # [1]
        angles = t.unsqueeze(-1) * self.freq  # [B, D/2]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [B, D]
