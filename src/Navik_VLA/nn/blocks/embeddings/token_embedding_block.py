"""Token lookup and positional embedding block for sequential decoder models."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="token_embedding_block")
class TokenEmbeddingBlock(nn.Module):
    """Embeds discrete token IDs and applies optional positional encoding.

    Args:
        vocab_size: Number of tokens in the vocabulary.
        model_dim: Output token embedding dimension.
        max_seq_len: Maximum supported sequence length for positional tables.
        positional_encoding: Optional Section 9.3 positional encoding config mapping.
    """

    input_ports = (PortSpec("token_ids", ("B", "T"), "int64"),)
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(
        self,
        vocab_size: int,
        model_dim: int,
        max_seq_len: int = 4096,
        positional_encoding: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, model_dim)
        self.max_seq_len = max_seq_len
        pe_type = (
            str(positional_encoding.get("type", "")).lower()
            if positional_encoding is not None
            else ""
        )
        self.pos_embedding: nn.Embedding | None = (
            nn.Embedding(max_seq_len, model_dim) if pe_type == "learned" else None
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Embed ``token_ids [B, T]`` into token representations ``[B, T, D]``."""
        tokens = self.embedding(token_ids)                                  # [B, T, D]
        if self.pos_embedding is not None:
            seq_len = token_ids.size(1)
            positions = torch.arange(seq_len, device=token_ids.device)      # [T]
            pos_emb = self.pos_embedding(positions).unsqueeze(0)            # [1, T, D]
            tokens = tokens + pos_emb.to(tokens.dtype)                      # [B, T, D]
        return tokens                                                       # [B, T, D]
