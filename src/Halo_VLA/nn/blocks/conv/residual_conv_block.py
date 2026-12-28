"""Residual 3x3 convolutional block with GroupNorm and GELU."""

from __future__ import annotations

from torch import Tensor, nn


def _make_group_norm(channels: int) -> nn.GroupNorm:
    """Pick the largest GroupNorm group count <= 8 that divides ``channels``."""
    groups = min(8, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class ResidualConvBlock(nn.Module):
    """Two 3x3 convolutions with GroupNorm, GELU, and a residual shortcut."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError(
                f"in_channels and out_channels must be positive, got {in_channels}, {out_channels}"
            )
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        self.conv1 = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, padding=1)
        self.norm1 = _make_group_norm(self.out_channels)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(self.out_channels, self.out_channels, kernel_size=3, padding=1)
        self.norm2 = _make_group_norm(self.out_channels)
        self.shortcut: nn.Module = (
            nn.Identity()
            if self.in_channels == self.out_channels
            else nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1)
        )
        self.out_act = nn.GELU()

    def forward(self, features: Tensor) -> Tensor:
        """Refine ``features (B, in_channels, H, W)`` to ``(B, out_channels, H, W)``."""
        # Step 1: first 3x3 conv + norm + GELU.
        hidden = self.conv1(features)  # (B, out_C, H, W)
        hidden = self.norm1(hidden)  # (B, out_C, H, W)
        hidden = self.act1(hidden)  # (B, out_C, H, W)

        # Step 2: second 3x3 conv + norm.
        hidden = self.conv2(hidden)  # (B, out_C, H, W)
        hidden = self.norm2(hidden)  # (B, out_C, H, W)

        # Step 3: add residual shortcut and apply output activation.
        residual = self.shortcut(features)  # (B, out_C, H, W)
        return self.out_act(hidden + residual)  # (B, out_C, H, W)
