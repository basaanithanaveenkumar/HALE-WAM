"""2x2 pixel-unshuffle projector: lossless 4x spatial token reduction on square grids."""

from __future__ import annotations

import math

import torch
from torch import nn


class PixelUnshuffleProjector(nn.Module):
    """Merge ``2x2`` adjacent patches into ``4 * vision_dim`` channels and project to ``llm_dim``.

    Square grids with side ``>= min_merge_side`` and divisible by ``scale_factor`` (e.g.
    ``14x14`` raw image patches -> ``49`` tokens, ``12x12`` TPV XY plane -> ``36`` tokens)
    are merged without pooling loss. Narrow rectangular grids (e.g. ``12x4`` XZ/YZ planes)
    are projected token-by-token so depth resolution is preserved.
    """

    def __init__(
        self,
        vision_dim: int = 512,
        llm_dim: int = 4096,
        *,
        scale_factor: int = 2,
        min_merge_side: int = 8,
    ) -> None:
        super().__init__()
        self.scale_factor = scale_factor
        self.min_merge_side = min_merge_side
        merged_dim = vision_dim * (scale_factor ** 2)
        self.merged_proj = nn.Sequential(
            nn.Linear(merged_dim, llm_dim),
            nn.LayerNorm(llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.plain_proj = nn.Sequential(
            nn.Linear(vision_dim, llm_dim),
            nn.LayerNorm(llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )

    def forward(self, img_features: torch.Tensor) -> torch.Tensor:
        """``img_features [B, N, V]`` -> ``[B, N_out, L]``."""
        batch_size, token_count, channels = img_features.shape
        side = math.isqrt(token_count)
        factor = self.scale_factor
        if (
            side * side == token_count
            and side >= self.min_merge_side
            and side % factor == 0
        ):
            new_side = side // factor
            grid = img_features.view(batch_size, side, side, channels)
            merged = (
                grid.view(batch_size, new_side, factor, new_side, factor, channels)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(batch_size, new_side * new_side, channels * (factor ** 2))
            )
            return self.merged_proj(merged)
        return self.plain_proj(img_features)
