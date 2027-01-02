"""One Q-Former layer: the queries talk, read the words and the robot state, then read the image."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.nn.layers.vita.qk_norm_attention import QKNormAttention


class SourceBlock(nn.Module):
    """Pre-norm self-attention, semantic cross-attention, visual cross-attention and feed-forward.

    Args:
        width: query width.
        num_heads, head_dim: attention shape.
        ffn_dim: hidden width of the feed-forward net.
    """

    def __init__(self, width: int, num_heads: int, head_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = QKNormAttention(width, num_heads, head_dim)
        self.semantic_norm = nn.LayerNorm(width)
        self.semantic_attention = QKNormAttention(width, num_heads, head_dim)
        self.visual_norm = nn.LayerNorm(width)
        self.visual_attention = QKNormAttention(width, num_heads, head_dim)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, width)
        )

    def forward(
        self,
        queries: torch.Tensor,
        semantic: torch.Tensor,
        semantic_mask: torch.Tensor,
        visual_keys: torch.Tensor,
        visual_values: torch.Tensor,
    ) -> torch.Tensor:
        """``queries [B, M, D]``, ``semantic [B, L, D]``, ``visual_* [B, P, D]`` -> ``[B, M, D]``."""
        # 1. The queries exchange what they know.
        normed = self.self_norm(queries)  # [B, M, D]
        queries = queries + self.self_attention(normed, normed)  # [B, M, D]
        # 2. They read the instruction and the robot state.
        queries = queries + self.semantic_attention(
            self.semantic_norm(queries), semantic, mask=semantic_mask
        )  # [B, M, D]
        # 3. They read the image.
        queries = queries + self.visual_attention(
            self.visual_norm(queries), visual_keys, visual_values
        )  # [B, M, D]
        # 4. Each query is processed on its own.
        return queries + self.ffn(self.ffn_norm(queries))  # [B, M, D]
