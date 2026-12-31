"""Batch-invariant RMSNorm with fixed-tile tree reduction."""

from __future__ import annotations

import torch
from torch import nn


class BatchInvariantRMSNorm(nn.Module):
    """RMSNorm whose per-row reduction order is identical regardless of batch size.

    Standard kernels can change reduction order or SIMD vectorization when ``B``
    varies, causing floating-point rounding drift across batch sizes. This layer
    processes each row independently over fixed ``tile_size`` blocks with a
    deterministic pairwise tree reduction so output values are bitwise invariant
    to batch size and companion rows.
    """

    def __init__(self, dim: int, eps: float = 1e-6, tile_size: int = 32) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"BatchInvariantRMSNorm requires dim >= 1, got {dim}")
        if eps <= 0.0:
            raise ValueError(f"BatchInvariantRMSNorm requires eps > 0, got {eps}")
        if tile_size < 1:
            raise ValueError(f"BatchInvariantRMSNorm requires tile_size >= 1, got {tile_size}")
        self.dim = dim
        self.eps = eps
        self.tile_size = tile_size
        self.weight = nn.Parameter(torch.ones(dim))

    @staticmethod
    def _tree_sum(values: torch.Tensor) -> torch.Tensor:
        """Deterministic pairwise tree sum along the last dimension."""
        cur = values  # [..., W]
        while cur.shape[-1] > 1:
            evens = cur[..., 0::2]  # [..., ceil(W/2)]
            odds = cur[..., 1::2]  # [..., floor(W/2)]
            paired = evens[..., : odds.shape[-1]] + odds  # [..., floor(W/2)]
            if evens.shape[-1] > odds.shape[-1]:
                cur = torch.cat([paired, evens[..., -1:]], dim=-1)  # [..., ceil(W/2)]
            else:
                cur = paired  # [..., W/2]
        return cur.squeeze(-1)  # [...]

    def _tiled_sum_of_squares(self, x: torch.Tensor) -> torch.Tensor:
        """Accumulate squared elements in fixed ``tile_size`` blocks per row."""
        acc = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)  # [...]
        for start in range(0, self.dim, self.tile_size):
            end = min(start + self.tile_size, self.dim)
            tile = x[..., start:end]  # [..., W]
            tile_sq = tile * tile  # [..., W]
            tile_sum = self._tree_sum(tile_sq)  # [...]
            acc = acc + tile_sum  # [...]
        return acc  # [...]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply batch-invariant RMSNorm to ``x`` of shape ``(..., dim)``."""
        if x.shape[-1] != self.dim:
            raise ValueError(
                f"BatchInvariantRMSNorm expected last dim {self.dim}, got {x.shape[-1]}"
            )
        orig_dtype = x.dtype
        sum_sq = self._tiled_sum_of_squares(x)  # [...]
        mean_sq = sum_sq / float(self.dim)  # [...]
        inv_rms = torch.rsqrt(mean_sq + self.eps)  # [...]
        normed = x * inv_rms.unsqueeze(-1)  # [..., dim]
        out = normed * self.weight  # [..., dim]
        return out.to(orig_dtype)  # [..., dim]
