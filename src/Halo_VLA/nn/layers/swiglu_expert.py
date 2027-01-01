"""SwiGLU feed-forward expert used inside Mixture-of-Experts blocks."""

from __future__ import annotations

import torch.nn.functional as functional
from torch import Tensor, nn


class SwigluExpert(nn.Module):
    """Two-branch gated linear unit expert with SiLU activation (no bias)."""

    def __init__(self, model_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(model_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(model_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, model_dim, bias=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Apply SwiGLU transformation preserving ``[B, T, model_dim]``."""
        gate = self.gate_proj(tokens)  # [..., H] linear gate branch
        gate = functional.silu(gate)  # [..., H] SiLU activation
        value = self.up_proj(tokens)  # [..., H] linear value branch
        hidden = gate * value  # [..., H] element-wise gating
        return self.down_proj(hidden)  # [..., D] output projection
