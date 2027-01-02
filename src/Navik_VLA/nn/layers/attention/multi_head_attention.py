"""Multi-head attention computed with PyTorch's fused ``scaled_dot_product_attention``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LAYERS
from Navik_VLA.nn.layers.attention.attention_mask import build_attention_mask
from Navik_VLA.nn.layers.attention.head_attention import HeadAttn
from Navik_VLA.nn.layers.positional import PositionalEncoding


@LAYERS.register_module(name="multi_head_attention")
class MultiHeadAttn(nn.Module):
    """``num_heads`` heads run in one fused (Flash Attention when available) call.

    Args:
        emb_dim: token width; must be divisible by ``num_heads``.
        num_heads: number of heads.
        drop_fact: dropout on the attention weights and on the output.
        causal_mask: let position ``i`` see only positions ``<= i``.

    Raises:
        NavikVLAConfigError: when ``emb_dim`` is not divisible by ``num_heads``.
    """

    input_ports = (
        PortSpec("inputs", ("B", "S", "D"), "floating"),
        PortSpec("pad_mask", ("B", "S"), "bool", optional=True),
    )
    output_ports = (PortSpec("output", ("B", "S", "D"), "floating"),)

    def __init__(
        self, emb_dim: int = 256, num_heads: int = 8, drop_fact: float = 0.0, causal_mask: bool = False
    ) -> None:
        super().__init__()
        if emb_dim % num_heads:
            raise NavikVLAConfigError(f"emb_dim {emb_dim} must be divisible by num_heads {num_heads}")
        self.em_dim = emb_dim
        self.num_heads = num_heads
        self.head_size = emb_dim // num_heads
        self.causal_mask = causal_mask
        self.heads = nn.ModuleList(
            [HeadAttn(emb_dim, head_size=self.head_size, drop_fact=drop_fact) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(drop_fact)

    def forward(
        self,
        inputs: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        positional: PositionalEncoding | None = None,
    ) -> torch.Tensor:
        """``inputs [B, S, D]`` -> ``[B, S, D]``; ``pad_mask [B, S]`` is 1 for real tokens."""
        batch, length, width = inputs.shape
        # 1. Project every head and stack them on a head axis.
        query = torch.stack([head.query_proj(inputs) for head in self.heads], dim=1)  # [B, H, S, D/H]
        key = torch.stack([head.key_proj(inputs) for head in self.heads], dim=1)  # [B, H, S, D/H]
        value = torch.stack([head.val_proj(inputs) for head in self.heads], dim=1)  # [B, H, S, D/H]
        # 2. Add position information to queries and keys (RoPE); other schemes leave them as is.
        if positional is not None:
            query, key = positional.rotate(query, key)  # [B, H, S, D/H]
        # 3. Attention over all heads at once.
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=build_attention_mask(pad_mask, length, self.causal_mask, inputs.device),
            dropout_p=self.dropout.p if self.training else 0.0,
        )  # [B, H, S, D/H]
        # 4. Concatenate the heads and mix them.
        output = output.transpose(1, 2).reshape(batch, length, width)  # [B, S, D]
        return self.dropout(self.proj(output))  # [B, S, D]
