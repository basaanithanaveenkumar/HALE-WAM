"""Step 2 of MoT: the experts' own queries, keys and values meet in one attention."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.layers.attention.attention_mask import build_attention_mask
from Navik_VLA.nn.layers.mot.per_expert import PerExpert
from Navik_VLA.nn.layers.positional import PositionalEncoding


class MoTJointAttention(nn.Module):
    """Causal attention over the whole sequence with per-expert projections.

    Every expert computes the queries, keys and values of its tokens with its own weights. The
    attention itself is shared: a token attends to every earlier token, whichever expert owns it.
    That is how the action query reads the video, the instruction and the frame queries.

    Args:
        emb_dim: token width; must be divisible by ``num_heads``.
        num_heads: attention heads, the same for every expert.
        dropout: dropout on the attention weights and on the output.

    Raises:
        NavikVLAConfigError: when ``emb_dim`` is not divisible by ``num_heads``.
    """

    def __init__(self, emb_dim: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if emb_dim % num_heads:
            raise NavikVLAConfigError(f"emb_dim {emb_dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_size = emb_dim // num_heads
        self.query_key_value = PerExpert(lambda: nn.Linear(emb_dim, 3 * emb_dim, bias=False))
        self.output = PerExpert(lambda: nn.Linear(emb_dim, emb_dim))
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        owner: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        positional: PositionalEncoding | None = None,
    ) -> torch.Tensor:
        """``x [B, S, D]``, ``owner [B, S]``, ``pad_mask [B, S]`` -> ``[B, S, D]``."""
        batch, length, width = x.shape
        # 1. Each expert projects its own tokens; all results sit in one sequence again.
        joined = self.query_key_value(x, owner)  # [B, S, 3D]
        # 2. Split into queries, keys and values, one slice per head.
        query, key, value = (
            part.reshape(batch, length, self.num_heads, self.head_size).transpose(1, 2)  # [B, H, S, D/H]
            for part in joined.chunk(3, dim=-1)
        )
        # 3. Add position information (RoPE rotates queries and keys).
        if positional is not None:
            query, key = positional.rotate(query, key)  # [B, H, S, D/H]
        # 4. One causal attention over all tokens of all experts.
        mixed = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=build_attention_mask(pad_mask, length, True, x.device),
            dropout_p=self.dropout.p if self.training else 0.0,
        )  # [B, H, S, D/H]
        # 5. Join the heads, then every expert mixes them with its own output projection.
        mixed = mixed.transpose(1, 2).reshape(batch, length, width)  # [B, S, D]
        return self.dropout(self.output(mixed, owner))  # [B, S, D]
