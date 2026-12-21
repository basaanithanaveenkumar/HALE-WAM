"""The contract of a decoder positional encoding."""

from __future__ import annotations

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """A scheme may change the input embeddings, the attention queries and keys, or neither.

    Both hooks return their input unchanged here, so a subclass overrides only the one it needs.
    """

    def encode_embeddings(self, x: torch.Tensor, empty_prefix: torch.Tensor | None = None) -> torch.Tensor:
        """Applied once to the decoder input ``[B, S, D]``.

        ``empty_prefix [B]`` counts leading padding tokens, which absolute schemes must not number.
        """
        return x

    def rotate(self, query: torch.Tensor, key: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Applied in every attention layer to ``[B, H, S, head_dim]`` queries and keys."""
        return query, key
