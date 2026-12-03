"""The contract every mixture-of-experts router fulfils."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch import nn


class Router(nn.Module, ABC):
    """Scores the experts for every token and keeps the best ``best_k``.

    Args:
        best_k: experts selected per token.
    """

    def __init__(self, best_k: int) -> None:
        super().__init__()
        self.best_k = best_k

    @property
    @abstractmethod
    def gate_layer(self) -> nn.Linear:
        """The noise-free ``token -> expert logits`` layer (used by export)."""

    @abstractmethod
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Expert logits ``[..., E]`` for tokens ``x [..., D]``."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``x [..., D]`` -> ``(weights [..., E], indices [..., best_k])``."""
        # 1. One score per expert.
        logits = self.logits(x)  # [..., E]
        # 2. Keep the best_k scores; everything else becomes -inf so softmax gives it weight 0.
        top_logits, indices = logits.topk(self.best_k, dim=-1)  # [..., K], [..., K]
        sparse = torch.full_like(logits, float("-inf")).scatter(-1, indices, top_logits)  # [..., E]
        return torch.softmax(sparse, dim=-1), indices  # [..., E], [..., K]
