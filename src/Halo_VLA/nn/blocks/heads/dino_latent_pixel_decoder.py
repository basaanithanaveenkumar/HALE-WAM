"""Lightweight learned Conv + Bilinear decoder from DINOv2 patch latents to RGB/Depth."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _make_group_norm(channels: int) -> nn.GroupNorm:
    """Pick the largest GroupNorm group count <= 8 that divides ``channels``."""
    groups = min(8, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class DinoLatentPixelDecoder(nn.Module):
    """Decode DINOv2 patch grids ``[B, dino_dim, H_d, W_d]`` to pixel/geometry frames.

    Uses 4 overlapping Bilinear + 3x3 Conv stages (16->32->64->112->224) plus an
    optional gated ``I(t)`` present-frame skip stem so fine textures remain crisp.
    """

    def __init__(
        self,
        dino_dim: int,
        out_channels: int,
        *,
        modality_slices: dict[str, tuple[int, int]] | None = None,
        highway_channels: int = 3,
        highway_gate_init: float = 0.1,
    ) -> None:
        super().__init__()
        if dino_dim <= 0 or out_channels <= 0:
            raise ValueError("dino_dim and out_channels must be positive")
        self.dino_dim = int(dino_dim)
        self.out_channels = int(out_channels)
        self.highway_channels = max(0, int(highway_channels))
        self.modality_slices: dict[str, tuple[int, int]] = {
            str(name): (int(start), int(stop))
            for name, (start, stop) in (modality_slices or {}).items()
            if int(stop) > int(start)
        }

        self.in_proj = nn.Sequential(
            nn.Conv2d(self.dino_dim, 256, kernel_size=3, padding=1),
            _make_group_norm(256),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(256, 192, kernel_size=3, padding=1),
            _make_group_norm(192),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, padding=1),
            _make_group_norm(128),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            _make_group_norm(64),
            nn.GELU(),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(64, 48, kernel_size=3, padding=1),
            _make_group_norm(48),
            nn.GELU(),
        )

        self.highway_stem: nn.Sequential | None = None
        self.highway_gate: nn.Parameter | None = None
        if self.highway_channels > 0:
            self.highway_stem = nn.Sequential(
                nn.Conv2d(self.highway_channels, 48, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(48, 48, kernel_size=3, padding=1),
            )
            self.highway_gate = nn.Parameter(torch.full((1,), float(highway_gate_init)))

        if self.modality_slices:
            self.heads = nn.ModuleDict()
            for name, (start, stop) in self.modality_slices.items():
                self.heads[name] = nn.Conv2d(48, stop - start, kernel_size=3, padding=1)
            self.single_head: nn.Conv2d | None = None
        else:
            self.heads = nn.ModuleDict()
            self.single_head = nn.Conv2d(48, self.out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        dino_grid: Tensor,
        height: int,
        width: int,
        present_frame: Tensor | None = None,
    ) -> Tensor:
        """Decode ``dino_grid [B, dino_dim, H_d, W_d]`` into ``[B, out_C, height, width]``."""
        # Step 1: project DINOv2 latent channels.
        hidden = self.in_proj(dino_grid)  # (B, 256, H_d, W_d)

        # Step 2: 4 smooth Bilinear + 3x3 Conv upsampling stages.
        hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)  # (B, 256, 2H_d, 2W_d)
        hidden = self.stage1(hidden)  # (B, 192, 2H_d, 2W_d)
        hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)  # (B, 192, 4H_d, 4W_d)
        hidden = self.stage2(hidden)  # (B, 128, 4H_d, 4W_d)
        mid_h, mid_w = max(1, height // 2), max(1, width // 2)
        hidden = F.interpolate(hidden, size=(mid_h, mid_w), mode="bilinear", align_corners=False)  # (B, 128, H/2, W/2)
        hidden = self.stage3(hidden)  # (B, 64, H/2, W/2)
        hidden = F.interpolate(hidden, size=(height, width), mode="bilinear", align_corners=False)  # (B, 64, H, W)
        hidden = self.stage4(hidden)  # (B, 48, H, W)

        # Step 3: optional gated I(t) spatial highway skip for fine texture preservation.
        if present_frame is not None and self.highway_stem is not None and self.highway_gate is not None:
            hw_in = present_frame.to(dtype=hidden.dtype)  # (B, C_hw, H_in, W_in)
            if hw_in.shape[-2:] != (height, width):
                hw_in = F.interpolate(hw_in, size=(height, width), mode="bilinear", align_corners=False)  # (B, C_hw, H, W)
            hw_feat = self.highway_stem(hw_in)  # (B, 48, H, W)
            hidden = hidden + self.highway_gate.to(hidden.dtype) * hw_feat  # (B, 48, H, W)

        # Step 4: decoupled per-modality 3x3 output heads.
        if self.single_head is not None:
            return self.single_head(hidden)  # (B, out_C, H, W)
        ordered = sorted(self.modality_slices.items(), key=lambda kv: kv[1][0])
        parts = [self.heads[name](hidden) for name, _ in ordered]  # list of (B, C_m, H, W)
        return torch.cat(parts, dim=1)  # (B, out_C, H, W)
