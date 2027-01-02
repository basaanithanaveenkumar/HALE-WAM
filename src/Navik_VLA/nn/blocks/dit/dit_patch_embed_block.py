"""DiT spatial patch embedding block with interpolatable positional table."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="dit_patch_embed_block")
class DiTPatchEmbedBlock(nn.Module):
    """Converts noisy spatial inputs into patch tokens with added 2D positional embeddings.

    Args:
        in_channels: Number of input channels.
        hidden_size: DiT token embedding dimension.
        patch_size: Square patch side length.
        max_resolution: Maximum spatial patch-grid resolution for the positional table.
    """

    input_ports = (PortSpec("x", ("B", "C", "H", "W"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "N", "D"), "floating"),)

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        patch_size: int,
        max_resolution: int = 16,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.max_res = max_resolution
        self.patch_embed = nn.Conv2d(
            in_channels,
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
        )
        num_patches = (max_resolution // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=True)

    def _positions(self, rows: int, cols: int) -> torch.Tensor:
        side = self.max_res // self.patch_size
        if rows == side and cols == side:
            return self.pos_embed                                               # [1, N, D]
        grid = self.pos_embed.reshape(1, side, side, -1).permute(0, 3, 1, 2)   # [1, D, side, side]
        grid = F.interpolate(grid, size=(rows, cols), mode="bilinear", align_corners=False)  # [1, D, rows, cols]
        return grid.flatten(2).permute(0, 2, 1)                                 # [1, rows*cols, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Patchify ``x [B, C, H, W]`` into tokens ``[B, N, D]``."""
        grid = self.patch_embed(x)                                              # [B, D, H/p, W/p]
        rows, cols = grid.shape[2], grid.shape[3]
        tokens = grid.flatten(2).transpose(1, 2)                                # [B, N, D]
        positions = self._positions(rows, cols).to(tokens.dtype)                # [1, N, D]
        return tokens + positions                                               # [B, N, D]
