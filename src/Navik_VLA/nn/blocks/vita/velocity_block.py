"""One layer of the action transformer, working on the single latent token."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.nn.layers.vita.qk_norm_attention import QKNormAttention


class VelocityBlock(nn.Module):
    """Time-modulated self-attention and feed-forward (adaLN with gates), without cross-attention.

    The released policy runs its action transformer with the language cross-attention switched
    off, on a sequence of exactly one token. Attention over one token puts all weight on that
    token, so here it acts as a linear map of the token; rotary position encoding at position 0
    changes nothing and is left out.

    Args:
        width: token width.
        num_heads, head_dim: attention shape.
        ffn_dim: feed-forward hidden width.
    """

    def __init__(self, width: int, num_heads: int, head_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_attention = QKNormAttention(width, num_heads, head_dim)
        self.norm1 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, width)
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, width) / width**0.5)

    def forward(self, x: torch.Tensor, time_modulation: torch.Tensor) -> torch.Tensor:
        """``x [B, 1, D]``, ``time_modulation [B, 6, D]`` -> ``[B, 1, D]``."""
        # 1. Six vectors from the time: shift, scale and gate for each of the two halves.
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (
            self.modulation + time_modulation
        ).chunk(
            6, dim=1
        )  # each [B, 1, D]
        # 2. Self-attention, shifted and scaled on the way in and gated on the way out.
        normed = self.norm1(x) * (1 + scale_a) + shift_a  # [B, 1, D]
        x = x + gate_a * self.self_attention(normed, normed)  # [B, 1, D]
        # 3. The same for the feed-forward net.
        normed = self.norm2(x) * (1 + scale_f) + shift_f  # [B, 1, D]
        return x + gate_f * self.ffn(normed)  # [B, 1, D]
