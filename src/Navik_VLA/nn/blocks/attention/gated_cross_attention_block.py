"""One tanh-gated cross-attention + tanh-gated feed-forward residual block (Flamingo style)."""

from __future__ import annotations

import torch
from torch import nn


class GatedCrossAttentionBlock(nn.Module):
    """Latents read the memory through gated cross-attention, then pass a gated feed-forward net.

    Args:
        dim: latent width.
        kv_dim: memory width.
        num_heads: attention heads.
        ffn_mult: feed-forward expansion factor.
        dropout: dropout inside attention and the feed-forward net.
        gate_init: initial gate value before ``tanh`` (0 starts the block as the identity).
    """

    def __init__(self, dim: int, kv_dim: int, num_heads: int, ffn_mult: int, dropout: float, gate_init: float) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, kdim=kv_dim, vdim=kv_dim, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )
        self.attn_gate = nn.Parameter(torch.full((1,), float(gate_init)))
        self.ffn_gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """``x [B, Q, D]``, ``memory [B, N, K]`` -> ``[B, Q, D]``."""
        # 1. Gated cross-attention, with a residual connection.
        attended = self.attn(self.attn_norm(x), memory, memory, need_weights=False)[0]  # [B, Q, D]
        x = x + torch.tanh(self.attn_gate) * attended  # [B, Q, D]
        # 2. Gated feed-forward, with a residual connection.
        return x + torch.tanh(self.ffn_gate) * self.ffn(self.ffn_norm(x))  # [B, Q, D]
