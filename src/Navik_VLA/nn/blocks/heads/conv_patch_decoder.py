"""Multi-stage upsampling conv decoder replacing linear DiT unpatchify.

Supports ``upsampler="bilinear"`` (default, preserving exact checkpoint keys)
and ``upsampler="dysample"`` (DySample + ResidualConvBlock stages).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from Navik_VLA.nn.blocks.conv.residual_conv_block import ResidualConvBlock, _make_group_norm
from Navik_VLA.nn.layers.upsampling.dy_sample import DySample


def _pick_groups(channels: int, max_groups: int = 4) -> int:
    """Pick the largest group count <= ``max_groups`` that divides ``channels``."""
    groups = min(max_groups, channels)
    while groups > 1 and channels % groups != 0:
        groups -= 1
    return groups


class ConvPatchDecoder(nn.Module):
    """Upsample a DiT token grid via 3 smooth upsampling + conv stages.

    Decouples per-modality output convolutions (e.g., RGB vs. metric depth) so
    neighboring patches blend seamlessly instead of showing 8x8 linear seams.
    """

    def __init__(
        self,
        hidden_size: int,
        out_channels: int,
        *,
        modality_slices: dict[str, tuple[int, int]] | None = None,
        base_channels: int = 256,
        upsampler: str = "bilinear",
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or out_channels <= 0:
            raise ValueError("hidden_size and out_channels must be positive")
        if base_channels <= 0:
            raise ValueError(f"base_channels must be positive, got {base_channels}")
        if upsampler not in ("bilinear", "dysample"):
            raise ValueError(f"upsampler must be 'bilinear' or 'dysample', got {upsampler!r}")
        self.hidden_size = int(hidden_size)
        self.out_channels = int(out_channels)
        self.upsampler = str(upsampler)
        self.modality_slices: dict[str, tuple[int, int]] = {
            str(name): (int(start), int(stop))
            for name, (start, stop) in (modality_slices or {}).items()
            if int(stop) > int(start)
        }

        c0 = max(32, int(base_channels))
        c1, c2, c3 = max(32, c0 // 2), max(32, c0 // 4), 32
        self.in_proj = nn.Sequential(
            nn.Conv2d(self.hidden_size, c0, kernel_size=1),
            _make_group_norm(c0),
            nn.GELU(),
        )
        if self.upsampler == "dysample":
            self.upsample1: DySample | None = DySample(c0, scale=2, groups=_pick_groups(c0))
            self.stage1: nn.Module = ResidualConvBlock(c0, c1)
            self.upsample2: DySample | None = DySample(c1, scale=2, groups=_pick_groups(c1))
            self.stage2: nn.Module = ResidualConvBlock(c1, c2)
            self.upsample3: DySample | None = DySample(c2, scale=2, groups=_pick_groups(c2))
            self.stage3: nn.Module = ResidualConvBlock(c2, c3)
        else:
            self.upsample1 = None
            self.upsample2 = None
            self.upsample3 = None
            self.stage1 = nn.Sequential(nn.Conv2d(c0, c1, kernel_size=3, padding=1), _make_group_norm(c1), nn.GELU())
            self.stage2 = nn.Sequential(nn.Conv2d(c1, c2, kernel_size=3, padding=1), _make_group_norm(c2), nn.GELU())
            self.stage3 = nn.Sequential(nn.Conv2d(c2, c3, kernel_size=3, padding=1), _make_group_norm(c3), nn.GELU())

        self._init_heads(c3)

    def _init_heads(self, in_channels: int) -> None:
        """Build zero-initialized per-modality or single 3x3 output heads."""
        if self.modality_slices:
            self.heads = nn.ModuleDict()
            for name, (start, stop) in self.modality_slices.items():
                head = nn.Conv2d(in_channels, stop - start, kernel_size=3, padding=1)
                nn.init.zeros_(head.weight)
                if head.bias is not None:
                    nn.init.zeros_(head.bias)
                self.heads[name] = head
            self.single_head: nn.Conv2d | None = None
        else:
            self.heads = nn.ModuleDict()
            self.single_head = nn.Conv2d(in_channels, self.out_channels, kernel_size=3, padding=1)
            nn.init.zeros_(self.single_head.weight)
            if self.single_head.bias is not None:
                nn.init.zeros_(self.single_head.bias)

    def forward(
        self,
        tokens: Tensor,
        rows: int,
        cols: int,
        height: int,
        width: int,
    ) -> Tensor:
        """Decode ``tokens [B, rows*cols, D]`` into ``[B, out_channels, height, width]``."""
        batch = tokens.shape[0]
        # Step 1: reshape token sequence into 2-D spatial grid and project channels.
        grid = tokens.transpose(1, 2).reshape(batch, self.hidden_size, rows, cols)  # [B, D, r, c]
        hidden = self.in_proj(grid)  # [B, c0, r, c]

        # Step 2: 3 upsampling + conv stages (DySample or bilinear).
        if self.upsample1 is not None and self.upsample2 is not None and self.upsample3 is not None:
            hidden = self.upsample1(hidden)  # [B, c0, 2r, 2c]
            hidden = self.stage1(hidden)  # [B, c1, 2r, 2c]
            hidden = self.upsample2(hidden)  # [B, c1, 4r, 4c]
            hidden = self.stage2(hidden)  # [B, c2, 4r, 4c]
            hidden = self.upsample3(hidden, size=(height, width))  # [B, c2, H, W]
            hidden = self.stage3(hidden)  # [B, c3, H, W]
        else:
            hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)  # [B, c0, 2r, 2c]
            hidden = self.stage1(hidden)  # [B, c1, 2r, 2c]
            hidden = F.interpolate(hidden, scale_factor=2.0, mode="bilinear", align_corners=False)  # [B, c1, 4r, 4c]
            hidden = self.stage2(hidden)  # [B, c2, 4r, 4c]
            hidden = F.interpolate(hidden, size=(height, width), mode="bilinear", align_corners=False)  # [B, c2, H, W]
            hidden = self.stage3(hidden)  # [B, c3, H, W]

        # Step 3: apply decoupled per-modality 3x3 output heads.
        if self.single_head is not None:
            return self.single_head(hidden)  # [B, out_C, H, W]
        ordered = sorted(self.modality_slices.items(), key=lambda kv: kv[1][0])
        parts = [self.heads[name](hidden) for name, _ in ordered]  # list of [B, C_m, H, W]
        return torch.cat(parts, dim=1)  # [B, out_C, H, W]
