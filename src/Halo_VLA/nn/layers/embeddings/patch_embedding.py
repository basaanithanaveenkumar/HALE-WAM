"""Cut an image into patches and embed each one."""

from __future__ import annotations

import torch
from torch import nn


class PatchEmb(nn.Module):
    """A convolution whose kernel and stride equal the patch size.

    Args:
        img_size: input side length.
        p_size: patch side length.
        in_chans: image channels.
        emb_dim: token width.
    """

    def __init__(self, img_size: int = 224, p_size: int = 16, in_chans: int = 3, emb_dim: int = 1024) -> None:
        super().__init__()
        self.img_size = img_size
        self.p_size = p_size
        self.num_pat = (img_size // p_size) ** 2
        self.proj = nn.Conv2d(in_chans, emb_dim, kernel_size=p_size, stride=p_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, C, H, W]`` -> ``[B, P, D]``."""
        grid = self.proj(x)  # [B, D, H/p, W/p]
        return grid.flatten(2).transpose(1, 2)  # [B, P, D]
