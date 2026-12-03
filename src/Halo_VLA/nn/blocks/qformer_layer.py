"""One Q-Former layer: query self-attention, optional cross-attention to vision, feed-forward."""

from __future__ import annotations

import torch
from torch import nn


class QFormerLayer(nn.Module):
    """Pre-norm block over the learned queries.

    Args:
        dim: query width.
        kv_dim: vision feature width.
        num_heads: attention heads.
        ffn_mult: feed-forward expansion factor.
        dropout: dropout inside attention and the feed-forward net.
        cross_attention: whether this layer also reads the vision features.
    """

    def __init__(
        self, dim: int, kv_dim: int, num_heads: int, ffn_mult: int, dropout: float, cross_attention: bool
    ) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(dim) if cross_attention else None
        self.cross_attn = (
            nn.MultiheadAttention(dim, num_heads, dropout=dropout, kdim=kv_dim, vdim=kv_dim, batch_first=True)
            if cross_attention
            else None
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )

    @property
    def has_cross_attention(self) -> bool:
        """True when the layer attends to the vision features."""
        return self.cross_attn is not None

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """``queries [B, Q, D]``, ``memory [B, N, K]`` -> ``[B, Q, D]``."""
        # 1. The queries look at each other.
        h = self.self_norm(queries)  # [B, Q, D]
        queries = queries + self.self_attn(h, h, h, need_weights=False)[0]  # [B, Q, D]
        # 2. On cross-attention layers they also read the vision features.
        if self.cross_attn is not None:
            h = self.cross_norm(queries)  # [B, Q, D]
            queries = queries + self.cross_attn(h, memory, memory, need_weights=False)[0]  # [B, Q, D]
        # 3. Feed-forward with a residual connection.
        return queries + self.ffn(self.ffn_norm(queries))  # [B, Q, D]
