"""Lightweight modality-specific spatial refinement head for unpatchified DiT outputs."""

from __future__ import annotations

import torch
from torch import nn


class ModalityPixelHead(nn.Module):
    """Per-modality residual spatial decoder applied after DiT unpatchification.

    A 3x3 depthwise-separable ConvNeXt-style residual block smooths patch-grid seams and
    decouples modality-specific gradients (e.g. high-frequency RGB edges vs. piecewise-smooth
    metric depth) with minimal parameter overhead.
    """

    def __init__(self, channels: int, *, hidden_channels: int = 32) -> None:
        super().__init__()
        self.channels = int(channels)
        self.hidden_channels = max(8, int(hidden_channels))
        self.in_conv = nn.Conv2d(self.channels, self.hidden_channels, kernel_size=3, padding=1)
        self.act1 = nn.GELU()
        self.dw_conv = nn.Conv2d(
            self.hidden_channels,
            self.hidden_channels,
            kernel_size=3,
            padding=1,
            groups=self.hidden_channels,
        )
        self.act2 = nn.GELU()
        self.out_conv = nn.Conv2d(self.hidden_channels, self.channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, C_m, H, W]`` -> refined modality frame ``[B, C_m, H, W]``."""
        h = self.act1(self.in_conv(x))  # [B, H_c, H, W]
        h = self.act2(self.dw_conv(h))  # [B, H_c, H, W]
        residual = self.out_conv(h)  # [B, C_m, H, W]
        return x + residual  # [B, C_m, H, W]
