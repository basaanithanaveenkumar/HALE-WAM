"""Q-Former (BLIP-2 style, vision-only): learned queries compress vision tokens.

``num_queries`` learned query vectors run through transformer layers; every
``cross_attention_freq``-th layer reads the vision features. ``[B, N, V] -> [B, Q, L]``.
"""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.blocks import QFormerLayer


class QFormer(nn.Module):
    """Learned-query transformer that maps vision features to ``num_queries`` LLM tokens.

    Args:
        vision_dim: channel size of the vision encoder tokens.
        llm_dim: hidden size of the language model the output is fed to.
        num_queries: number of output tokens (the number of image tokens the LLM sees).
        hidden_dim: internal width; ``None`` uses ``min(llm_dim, 768)``.
        num_layers: transformer layers.
        num_heads: attention heads (must divide ``hidden_dim``).
        cross_attention_freq: layer ``i`` gets cross-attention when ``i % freq == 0``
            (BLIP-2 uses 2; 1 means every layer).
        ffn_mult: feed-forward expansion factor.
        dropout: dropout inside attention and the FFN.
    """

    def __init__(
        self,
        vision_dim: int,
        llm_dim: int,
        *,
        num_queries: int = 32,
        hidden_dim: int | None = None,
        num_layers: int = 2,
        num_heads: int = 8,
        cross_attention_freq: int = 1,
        ffn_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or min(llm_dim, 768)
        if hidden_dim % num_heads:
            raise NavikVLAConfigError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")
        if cross_attention_freq < 1:
            raise NavikVLAConfigError("cross_attention_freq must be >= 1")
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, hidden_dim) * 0.02)
        self.memory_norm = nn.LayerNorm(vision_dim)
        self.layers = nn.ModuleList(
            QFormerLayer(
                hidden_dim,
                vision_dim,
                num_heads,
                ffn_mult,
                dropout,
                cross_attention=(i % cross_attention_freq == 0),
            )
            for i in range(num_layers)
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, llm_dim)

    def output_tokens(self, num_input_tokens: int | None = None) -> int:
        """Number of tokens produced per image (independent of the input length)."""
        del num_input_tokens
        return self.num_queries

    def forward(self, vision_features: torch.Tensor) -> torch.Tensor:
        """``vision_features [B, N, V]`` -> ``[B, Q, L]``."""
        # 1. Normalise the vision tokens and start from the learned queries.
        memory = self.memory_norm(vision_features)  # [B, N, V]
        queries = self.query_tokens.expand(vision_features.shape[0], -1, -1).to(memory.dtype)  # [B, Q, D]
        # 2. Refine the queries.
        for layer in self.layers:
            queries = layer(queries, memory)  # [B, Q, D]
        # 3. Project to the language model width.
        return self.out_proj(self.out_norm(queries))  # [B, Q, L]
