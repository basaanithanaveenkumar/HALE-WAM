"""REPA (Representation Alignment) projection head for intermediate DiT tokens."""

from __future__ import annotations

import torch
from torch import nn


class RepaProjector(nn.Module):
    """Projects intermediate DiT spatial tokens into a semantic teacher space (e.g. DINOv2).

    Used during training to align DiT hidden states with clean self-supervised vision features
    via cosine similarity (REPA, Yu et al. ICLR 2025), avoiding noisy latent concatenation at
    the DiT input and adding zero test-time overhead.
    """

    def __init__(
        self,
        hidden_size: int,
        target_dim: int,
        *,
        bottleneck_dim: int = 256,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.target_dim = int(target_dim)
        self.bottleneck_dim = int(bottleneck_dim)
        self.norm = nn.LayerNorm(self.hidden_size, eps=1e-6)
        self.net = nn.Sequential(
            nn.Linear(self.hidden_size, self.bottleneck_dim),
            nn.SiLU(),
            nn.Linear(self.bottleneck_dim, self.target_dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens [B, N, D]`` -> projected alignment features ``[B, N, target_dim]``."""
        normed = self.norm(tokens)  # [B, N, D]
        out = self.net(normed)  # [B, N, target_dim]
        return out
