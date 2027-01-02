"""One MoT layer: per-expert norms and feed-forward nets around a joint attention."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from Navik_VLA.nn.blocks.mot.mot_joint_attention import MoTJointAttention
from Navik_VLA.nn.layers.mot.per_expert import PerExpert
from Navik_VLA.nn.layers.positional import PositionalEncoding


class MoTBlock(nn.Module):
    """Pre-norm block: ``x + attention(norm(x))``, then ``x + feed_forward(norm(x))``.

    Only the attention mixes tokens. Norms and feed-forward nets belong to one expert each.

    Args:
        emb_dim: token width.
        num_heads: attention heads.
        build_feed_forward: makes one expert's feed-forward net (dense or mixture of experts).
        dropout: dropout in the attention.
    """

    def __init__(
        self, emb_dim: int, num_heads: int, build_feed_forward: Callable[[], nn.Module], dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.attention_norm = PerExpert(lambda: nn.LayerNorm(emb_dim))
        self.attention = MoTJointAttention(emb_dim, num_heads, dropout)
        self.feed_forward_norm = PerExpert(lambda: nn.LayerNorm(emb_dim))
        self.feed_forward = PerExpert(build_feed_forward)

    def forward(
        self,
        x: torch.Tensor,
        owner: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        positional: PositionalEncoding | None = None,
    ) -> torch.Tensor:
        """``x [B, S, D]``, ``owner [B, S]`` -> ``[B, S, D]``."""
        # 1. Normalise each token with its expert's norm, attend jointly, add the residual.
        x = x + self.attention(self.attention_norm(x, owner), owner, pad_mask, positional)  # [B, S, D]
        # 2. Normalise again, run each expert's feed-forward net, add the residual.
        return x + self.feed_forward(self.feed_forward_norm(x, owner), owner)  # [B, S, D]
