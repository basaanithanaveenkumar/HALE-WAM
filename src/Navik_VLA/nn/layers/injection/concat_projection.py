"""Concatenation-and-projection input injection layer (Huginn style)."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError, ShapeMismatchError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LAYERS


@LAYERS.register_module(name="concat_projection")
class ConcatProjection(nn.Module):
    """Injects ``input`` into ``state`` via ``W_p [state, input]`` (``2D -> D``)."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, bias: bool = False) -> None:
        """Initialize linear projection from ``2 * model_dim`` to ``model_dim``."""
        super().__init__()
        if model_dim <= 0:
            raise ConfigSchemaError(f"ConcatProjection model_dim must be positive, got {model_dim}.")
        self.model_dim = model_dim
        self.proj = nn.Linear(2 * model_dim, model_dim, bias=bias)

    def forward(self, state: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
        """Concatenate ``state`` and ``input`` along ``D`` and project back to ``D``."""
        if state.shape != input.shape:
            raise ShapeMismatchError(
                f"ConcatProjection requires matching shapes, got {tuple(state.shape)} and {tuple(input.shape)}."
            )
        joined = torch.cat([state, input], dim=-1)  # [B, T, 2*D]
        return self.proj(joined)  # [B, T, D]
