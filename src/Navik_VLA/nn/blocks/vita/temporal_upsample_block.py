"""One doubling of the time axis in the action decoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.nn.blocks.vita.temporal_residual_block import TemporalResidualBlock


class TemporalUpsampleBlock(nn.Module):
    """Interpolate to twice the length, change channels, refine.

    Args:
        in_channels, out_channels: feature channels before and after.
        norm_groups: GroupNorm groups of the refinement.
    """

    def __init__(self, in_channels: int, out_channels: int, norm_groups: int = 8) -> None:
        super().__init__()
        self.channel_projection = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.residual = TemporalResidualBlock(out_channels, norm_groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, C_in, T]`` -> ``[B, C_out, 2T]``."""
        # 1. Twice as many time steps, filled in linearly.
        x = F.interpolate(x, scale_factor=2.0, mode="linear", align_corners=False)  # [B, C_in, 2T]
        # 2. New channel count, then a local refinement.
        return self.residual(self.channel_projection(x))  # [B, C_out, 2T]
