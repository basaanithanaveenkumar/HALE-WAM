"""The toy network ``u(z, r, t)``."""

from __future__ import annotations

import math

import torch
from torch import nn


class ToyVelocityNet(nn.Module):
    """A small MLP over a 2-D point and the two times of an interval.

    Args:
        width: hidden width.
        frequencies: sine and cosine pairs per time.
    """

    def __init__(self, width: int = 128, frequencies: int = 6) -> None:
        super().__init__()
        self.register_buffer("omega", math.pi * 2.0 ** torch.arange(frequencies), persistent=False)
        inputs = 2 + 2 * (1 + 2 * frequencies)
        self.net = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2),
        )

    def _time(self, value: torch.Tensor) -> torch.Tensor:
        angles = value[:, None] * self.omega  # [N, F]
        return torch.cat([value[:, None], angles.sin(), angles.cos()], dim=1)  # [N, 1 + 2F]

    def forward(self, z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``z [N, 2]``, ``r, t [N]`` -> velocity ``[N, 2]``."""
        # The interval is given as its start and its length.
        return self.net(torch.cat([z, self._time(r), self._time(t - r)], dim=1))  # [N, 2]
