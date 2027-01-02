"""Multi-head attention with normalised queries and keys, and separate key and value inputs."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.layers.vita.rms_norm import RMSNorm


class QKNormAttention(nn.Module):
    """Attention of ``query`` over a memory whose keys and values may come from different tensors.

    The Q-Former reads the video transformer's final-layer keys and values, which are two
    different tensors; ordinary self- and cross-attention pass the same tensor twice.

    Args:
        width: token width.
        num_heads: attention heads.
        head_dim: width of one head.

    Raises:
        NavikVLAConfigError: for a non-positive size.
    """

    def __init__(self, width: int, num_heads: int, head_dim: int) -> None:
        super().__init__()
        if min(width, num_heads, head_dim) <= 0:
            raise NavikVLAConfigError(
                f"attention sizes must be positive, got {(width, num_heads, head_dim)}"
            )
        self.num_heads = num_heads
        inner = num_heads * head_dim
        self.q = nn.Linear(width, inner)
        self.k = nn.Linear(width, inner)
        self.v = nn.Linear(width, inner)
        self.o = nn.Linear(inner, width)
        self.norm_q = RMSNorm(inner)
        self.norm_k = RMSNorm(inner)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, inner = x.shape
        return x.view(batch, length, self.num_heads, inner // self.num_heads).transpose(
            1, 2
        )  # [B, H, L, D/H]

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``query [B, S, D]``, ``keys, values [B, L, D]``, ``mask [B, L]`` (True = may attend) -> ``[B, S, D]``."""
        values = keys if values is None else values  # [B, L, D]
        # 1. Project; queries and keys are normalised, values are not.
        q = self._split(self.norm_q(self.q(query)))  # [B, H, S, D/H]
        k = self._split(self.norm_k(self.k(keys)))  # [B, H, L, D/H]
        v = self._split(self.v(values))  # [B, H, L, D/H]
        # 2. Attend, hiding the memory slots the mask rules out.
        attn_mask = None if mask is None else mask[:, None, None, :]  # [B, 1, 1, L]
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # [B, H, S, D/H]
        # 3. Join the heads and mix them.
        return self.o(mixed.transpose(1, 2).flatten(2))  # [B, S, D]
