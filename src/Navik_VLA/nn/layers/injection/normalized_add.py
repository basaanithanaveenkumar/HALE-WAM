"""Normalized additive input injection layer (Dory 1.0 style)."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError, ShapeMismatchError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LAYERS


@LAYERS.register_module(name="normalized_add")
class NormalizedAdd(nn.Module):
    """Injects ``input`` into ``state`` via parameter-free ``scale * L2Norm(state + input)``."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, eps: float = 1e-6, scale: float = 1.0) -> None:
        """Initialize parameter-free normalized addition with ``eps`` and ``scale``."""
        super().__init__()
        if eps <= 0:
            raise ConfigSchemaError(f"NormalizedAdd eps must be positive, got {eps}.")
        if scale <= 0:
            raise ConfigSchemaError(f"NormalizedAdd scale must be positive, got {scale}.")
        self.eps = eps
        self.scale = scale

    def forward(self, state: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
        """Return ``scale * L2Norm(state + input)`` with zero learned parameters."""
        if state.shape != input.shape:
            raise ShapeMismatchError(
                f"NormalizedAdd requires matching shapes, got {tuple(state.shape)} and {tuple(input.shape)}."
            )
        summed = state + input  # [B, T, D]
        denom = summed.pow(2).sum(dim=-1, keepdim=True).add(self.eps).sqrt()  # [B, T, 1]
        return (summed / denom) * self.scale  # [B, T, D]
