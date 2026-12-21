"""The MLP vision projector: one language token per vision token."""

from __future__ import annotations

import torch
from torch import nn


class ImageProjector(nn.Module):
    """Three linear layers that widen from ``vision_dim`` to ``llm_dim``.

    Args:
        vision_dim: vision token width.
        llm_dim: language model width.
    """

    def __init__(self, vision_dim: int = 512, llm_dim: int = 4096) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(vision_dim, llm_dim // 4),
            nn.LayerNorm(llm_dim // 4),
            nn.GELU(),
            nn.Linear(llm_dim // 4, llm_dim // 2),
            nn.LayerNorm(llm_dim // 2),
            nn.GELU(),
            nn.Linear(llm_dim // 2, llm_dim),
        )

    def forward(self, img_features: torch.Tensor) -> torch.Tensor:
        """``img_features [B, N, V]`` -> ``[B, N, L]``."""
        return self.proj(img_features)  # [B, N, L]
