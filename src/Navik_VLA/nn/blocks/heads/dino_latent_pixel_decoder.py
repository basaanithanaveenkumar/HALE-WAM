"""Lightweight learned decoder from DINOv2 patch latents to RGB/Depth.

Supports ``upsampler="bilinear"`` (default, preserving exact checkpoint keys)
and ``upsampler="dysample"`` (DySample + ResidualConvBlock stages).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from Navik_VLA.nn.blocks.conv.residual_conv_block import ResidualConvBlock, _make_group_norm
from Navik_VLA.nn.layers.upsampling.dy_sample import DySample


class DinoLatentPixelDecoder(nn.Module):
    """Decode DINOv2 patch grids ``[B, dino_dim, H_d, W_d]`` to pixel/geometry frames.

    Uses 4 upsampling + conv stages plus an optional gated ``I(t)`` present-frame
    skip stem so fine textures remain crisp.
    """

    def __init__(
        self,
        dino_dim: int,
        out_channels: int,
        *,
        modality_slices: dict[str, tuple[int, int]] | None = None,
        highway_channels: int = 3,
        highway_gate_init: float = 0.1,
        upsampler: str = "bilinear",
    ) -> None:
        super().__init__()
        if dino_dim <= 0 or out_channels <= 0:
            raise ValueError("dino_dim and out_channels must be positive")
        if upsampler not in ("bilinear", "dysample"):
            raise ValueError(f"upsampler must be 'bilinear' or 'dysample', got {upsampler!r}")
        self.dino_dim = int(dino_dim)
        self.out_channels = int(out_channels)
        self.highway_channels = max(0, int(highway_channels))
        self.upsampler = str(upsampler)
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
        if self.upsampler == "dysample":
            self.upsample1: DySample | None = DySample(256, scale=2, groups=4)
            self.stage1: nn.Module = ResidualConvBlock(256, 192)
            self.upsample2: DySample | None = DySample(192, scale=2, groups=4)
            self.stage2: nn.Module = ResidualConvBlock(192, 128)
            self.upsample3: DySample | None = DySample(128, scale=2, groups=4)
            self.stage3: nn.Module = ResidualConvBlock(128, 64)
            self.upsample4: DySample | None = DySample(64, scale=2, groups=4)
            self.stage4: nn.Module = ResidualConvBlock(64, 48)
        else:
            self.upsample1 = None
            self.upsample2 = None
            self.upsample3 = None
            self.upsample4 = None
            self.stage1 = nn.Sequential(nn.Conv2d(256, 192, kernel_size=3, padding=1), _make_group_norm(192), nn.GELU())
            self.stage2 = nn.Sequential(nn.Conv2d(192, 128, kernel_size=3, padding=1), _make_group_norm(128), nn.GELU())
            self.stage3 = nn.Sequential(nn.Conv2d(128, 64, kernel_size=3, padding=1), _make_group_norm(64), nn.GELU())
            self.stage4 = nn.Sequential(nn.Conv2d(64, 48, kernel_size=3, padding=1), _make_group_norm(48), nn.GELU())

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
        hidden = self.in_proj(dino_grid)  # [B, 256, H_d, W_d]

        # Step 2: 4 upsampling + conv stages (DySample or bilinear).
        mid_h, mid_w = max(1, height // 2), max(1, width // 2)
        if (
            self.upsample1 is not None
            and self.upsample2 is not None
            and self.upsample3 is not None
            and self.upsample4 is not None
        ):
            hidden = self.upsample1(hidden)  # [B, 256, 2H_d, 2W_d]
            hidden = self.stage1(hidden)  # [B, 192, 2H_d, 2W_d]
            hidden = self.upsample2(hidden)  # [B, 192, 4H_d, 4W_d]
            hidden = self.stage2(hidden)  # [B, 128, 4H_d, 4W_d]
            hidden = self.upsample3(hidden, size=(mid_h, mid_w))  # [B, 128, H/2, W/2]
            hidden = self.stage3(hidden)  # [B, 64, H/2, W/2]
            hidden = self.upsample4(hidden, size=(height, width))  # [B, 64, H, W]
            hidden = self.stage4(hidden)  # [B, 48, H, W]
        else:
            hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)  # [B, 256, 2H_d, 2W_d]
            hidden = self.stage1(hidden)  # [B, 192, 2H_d, 2W_d]
            hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)  # [B, 192, 4H_d, 4W_d]
            hidden = self.stage2(hidden)  # [B, 128, 4H_d, 4W_d]
            hidden = F.interpolate(hidden, size=(mid_h, mid_w), mode="bilinear", align_corners=False)  # [B, 128, H/2, W/2]
            hidden = self.stage3(hidden)  # [B, 64, H/2, W/2]
            hidden = F.interpolate(hidden, size=(height, width), mode="bilinear", align_corners=False)  # [B, 64, H, W]
            hidden = self.stage4(hidden)  # [B, 48, H, W]

        # Step 3: optional gated I(t) spatial highway skip for fine texture preservation.
        if present_frame is not None and self.highway_stem is not None and self.highway_gate is not None:
            hw_in = present_frame.to(dtype=hidden.dtype)  # [B, C_hw, H_in, W_in]
            if hw_in.shape[-2:] != (height, width):
                hw_in = F.interpolate(hw_in, size=(height, width), mode="bilinear", align_corners=False)  # [B, C_hw, H, W]
            hw_feat = self.highway_stem(hw_in)  # [B, 48, H, W]
            hidden = hidden + self.highway_gate.to(hidden.dtype) * hw_feat  # [B, 48, H, W]

        # Step 4: decoupled per-modality 3x3 output heads.
        if self.single_head is not None:
            return self.single_head(hidden)  # [B, out_C, H, W]
        ordered = sorted(self.modality_slices.items(), key=lambda kv: kv[1][0])
        parts = [self.heads[name](hidden) for name, _ in ordered]  # list of [B, C_m, H, W]
        return torch.cat(parts, dim=1)  # [B, out_C, H, W]
