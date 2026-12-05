"""Stands in for the frozen text encoder of VITA-WAM."""

from __future__ import annotations

import torch
from torch import nn


class ToyTextEncoder(nn.Module):
    """One embedding per instruction.

    Args:
        vocabulary: number of instructions.
        width: token width.
    """

    def __init__(self, vocabulary: int, width: int = 128) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, width)

    def forward(self, instruction: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``instruction [B]`` -> ``tokens [B, 1, D]``, ``mask [B, 1]``."""
        tokens = self.embedding(instruction).unsqueeze(1)  # [B, 1, D]
        mask = torch.ones(
            instruction.shape[0], 1, dtype=torch.bool, device=instruction.device
        )  # [B, 1]
        return tokens, mask
