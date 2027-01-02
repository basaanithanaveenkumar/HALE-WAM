"""A trained position table added to the decoder input (checkpoints from before RoPE)."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.exceptions import ModelInputError
from Navik_VLA.nn.layers.positional.positional_encoding import PositionalEncoding
from Navik_VLA.nn.layers.positional.registry import POSITIONAL_ENCODINGS


@POSITIONAL_ENCODINGS.register_module(name="learned")
class LearnedPositionalEncoding(PositionalEncoding):
    """One trained vector per position. The weight is named ``weight``, as in old checkpoints.

    Args:
        emb_dim: decoder width.
        max_length: longest sequence.
    """

    def __init__(self, emb_dim: int, max_length: int, **_unused: object) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(max_length, emb_dim))
        nn.init.normal_(self.weight)

    def encode_embeddings(self, x: torch.Tensor, empty_prefix: torch.Tensor | None = None) -> torch.Tensor:
        """``x [B, S, D]`` plus the table rows of each token's position, counted after ``empty_prefix [B]``.

        Raises:
            ModelInputError: when ``S`` is longer than the table.
        """
        length = x.shape[1]
        if length > self.weight.shape[0]:
            raise ModelInputError(f"sequence of {length} tokens exceeds max_position_embeddings={self.weight.shape[0]}")
        if empty_prefix is None:
            return x + self.weight[:length].unsqueeze(0)  # [B, S, D]
        positions = torch.arange(length, device=x.device)[None] - empty_prefix[:, None]  # [B, S]
        return x + self.weight[positions.clamp(min=0)]  # [B, S, D]
