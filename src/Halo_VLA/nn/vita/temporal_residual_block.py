"""A residual refinement over a channel-first time sequence."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class TemporalResidualBlock(nn.Module):
    """``x + conv(silu(norm(conv(silu(norm(x))))))``.

    Args:
        channels: feature channels.
        norm_groups: requested GroupNorm groups; reduced to a divisor of ``channels``.
    """

    def __init__(self, channels: int, norm_groups: int = 8) -> None:
        super().__init__()
        groups = math.gcd(channels, norm_groups)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, C, T]`` -> ``[B, C, T]``."""
        # 1. Two normalised convolutions.
        hidden = self.conv1(F.silu(self.norm1(x)))  # [B, C, T]
        hidden = self.conv2(F.silu(self.norm2(hidden)))  # [B, C, T]
        # 2. Added back onto the input.
        return x + hidden  # [B, C, T]
