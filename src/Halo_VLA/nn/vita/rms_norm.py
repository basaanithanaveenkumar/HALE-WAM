"""Root-mean-square normalisation, used on attention queries and keys."""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """``x / rms(x) * weight`` over the last dimension.

    Args:
        dim: width of the last dimension.
        eps: keeps the division finite.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x [..., D]`` -> ``[..., D]``."""
        # 1. Compute in full precision: the squared mean loses too much under mixed precision.
        wide = x.float()  # [..., D]
        unit = wide * torch.rsqrt(wide.pow(2).mean(dim=-1, keepdim=True) + self.eps)  # [..., D]
        # 2. Back to the input type, then the learned scale.
        return unit.to(x.dtype) * self.weight  # [..., D]
