"""DiT unpatchification head projecting token sequences back to spatial velocity maps."""

from __future__ import annotations

import math

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="dit_unpatch_head")
class DiTUnpatchHead(nn.Module):
    """Applies final normalization, linear projection, and unpatchify to reconstruct images.

    Args:
        hidden_size: Input DiT token dimension.
        out_channels: Number of output spatial channels.
        patch_size: Square patch side length.
        resolution: Default spatial patch-grid side length.
    """

    input_ports = (PortSpec("tokens", ("B", "N", "D"), "floating"),)
    output_ports = (PortSpec("velocity", ("B", "C_out", "H", "W"), "floating"),)

    def __init__(
        self,
        hidden_size: int,
        out_channels: int,
        patch_size: int,
        resolution: int = 16,
    ) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.patch_size = patch_size
        self.resolution = resolution
        self.final_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.unpatch_embed = nn.Linear(hidden_size, patch_size * patch_size * out_channels)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Unpatchify ``tokens [B, N, D]`` into velocity map ``[B, C_out, H, W]``."""
        batch, num_tokens, _ = tokens.shape
        p = self.patch_size
        default_side = self.resolution // p
        side = default_side if num_tokens == default_side * default_side else math.isqrt(num_tokens)
        height = side * p
        width = side * p
        normed = self.final_norm(tokens)                                             # [B, N, D]
        patches = self.unpatch_embed(normed)                                         # [B, N, p*p*out_C]
        patches = patches.reshape(batch, side, side, p, p, self.out_channels)        # [B, rows, cols, p, p, out_C]
        patches = patches.permute(0, 5, 1, 3, 2, 4).contiguous()                     # [B, out_C, rows, p, cols, p]
        return patches.reshape(batch, self.out_channels, height, width)              # [B, out_C, H, W]
