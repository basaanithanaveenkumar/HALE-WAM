"""One SwiGLU feed-forward expert."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Expert(nn.Module):
    """``w2(silu(w1(x)) * w3(x))``.

    Args:
        emb_dim: token width.
        hid_dim: hidden width.
        dropout: dropout on the output.
    """

    def __init__(self, emb_dim: int, hid_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w1 = nn.Linear(emb_dim, hid_dim, bias=False)
        self.w2 = nn.Linear(hid_dim, emb_dim, bias=False)
        self.w3 = nn.Linear(emb_dim, hid_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [..., D]`` -> ``[..., D]``."""
        gated = F.silu(self.w1(x)) * self.w3(x)  # [..., H]
        return self.dropout(self.w2(gated))  # [..., D]
