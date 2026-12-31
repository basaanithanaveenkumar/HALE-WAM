"""Batch-invariant Linear layer using fixed K-blocked tree reduction."""

from __future__ import annotations

import math

import torch
from torch import nn


class BatchInvariantLinear(nn.Module):
    """Linear projection with fixed K-tile accumulation order independent of batch size.

    Dynamic BLAS/cuBLAS/OpenMP heuristics often switch between GEMV (``B=1``) and
    different Split-K/Stream-K GEMM tilings (``B>1``), changing floating-point
    summation order. This layer computes each output row over fixed ``tile_size``
    slices along ``in_features`` using elementwise multiplication followed by a
    deterministic pairwise tree reduction so every row is bitwise invariant to ``B``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        tile_size: int = 32,
    ) -> None:
        super().__init__()
        if in_features < 1:
            raise ValueError(f"BatchInvariantLinear requires in_features >= 1, got {in_features}")
        if out_features < 1:
            raise ValueError(
                f"BatchInvariantLinear requires out_features >= 1, got {out_features}"
            )
        if tile_size < 1:
            raise ValueError(f"BatchInvariantLinear requires tile_size >= 1, got {tile_size}")
        self.in_features = in_features
        self.out_features = out_features
        self.tile_size = tile_size
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize weights and optional bias matching ``nn.Linear``."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project ``x`` of shape ``(..., in_features)`` to ``(..., out_features)``."""
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"BatchInvariantLinear expected last dim {self.in_features}, got {x.shape[-1]}"
            )
        leading_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)  # [N, K]
        n_rows = x_flat.shape[0]
        acc = torch.zeros(
            (n_rows, self.out_features), dtype=x.dtype, device=x.device
        )  # [N, out]
        for start in range(0, self.in_features, self.tile_size):
            end = min(start + self.tile_size, self.in_features)
            x_tile = x_flat[:, start:end]  # [N, W]
            w_tile = self.weight[:, start:end]  # [out, W]
            prod = x_tile.unsqueeze(1) * w_tile.unsqueeze(0)  # [N, out, W]
            partial = self._tree_sum(prod)  # [N, out]
            acc = acc + partial  # [N, out]
        if self.bias is not None:
            acc = acc + self.bias.unsqueeze(0)  # [N, out]
        return acc.reshape(*leading_shape, self.out_features)  # [..., out]

    @classmethod
    def from_linear(cls, linear: nn.Linear, tile_size: int = 32) -> BatchInvariantLinear:
        """Construct a ``BatchInvariantLinear`` copying parameters from ``nn.Linear``."""
        if not isinstance(linear, nn.Linear):
            raise ValueError(
                f"from_linear expected torch.nn.Linear, got {type(linear).__name__}"
            )
        layer = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            bias=linear.bias is not None,
            tile_size=tile_size,
        )
        with torch.no_grad():
            layer.weight.copy_(linear.weight)
            if linear.bias is not None and layer.bias is not None:
                layer.bias.copy_(linear.bias)
        return layer
