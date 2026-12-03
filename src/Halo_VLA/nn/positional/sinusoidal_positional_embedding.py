"""The fixed sine / cosine position table of the original Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn

from Halo_VLA.exceptions import ModelInputError


class SinusoidalPositionalEmbedding(nn.Module):
    """Adds a fixed (not trained) position table to the token embeddings.

    Args:
        d_model: token width (even).
        max_len: longest supported sequence.
    """

    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [L, 1]
        frequency = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # [D/2]
        table = torch.zeros(max_len, d_model)  # [L, D]
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("pe", table.unsqueeze(0))  # [1, L, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [B, S, D]`` -> ``x`` plus the first ``S`` rows of the table.

        Raises:
            ModelInputError: when ``S`` is longer than the table.
        """
        length = x.size(1)
        if length > self.pe.size(1):
            raise ModelInputError(f"sequence of {length} tokens exceeds max_len={self.pe.size(1)}")
        return x + self.pe[:, :length, :]  # [B, S, D]
