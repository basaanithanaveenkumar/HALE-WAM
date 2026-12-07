"""A two-layer tanh MLP that normalises its input with stored statistics."""

from __future__ import annotations

import torch
from torch import nn


class NormalizedMLP(nn.Module):
    """``x [B, in_dim]`` -> ``[B, out_dim]``. ``mu``/``sd`` are saved with the weights."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )
        self.register_buffer("mu", torch.zeros(in_dim))
        self.register_buffer("sd", torch.ones(in_dim))

    def set_statistics(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        """Set the input mean and standard deviation ``[in_dim]``."""
        self.mu.copy_(mu)
        self.sd.copy_(sd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [..., in_dim]`` -> ``[..., out_dim]``."""
        normalized = (x - self.mu) / self.sd  # [..., in_dim]
        return self.net(normalized)  # [..., out_dim]
