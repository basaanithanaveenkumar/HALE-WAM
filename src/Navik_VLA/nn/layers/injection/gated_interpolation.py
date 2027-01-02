"""Gated interpolation input injection layer."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError, ShapeMismatchError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LAYERS


@LAYERS.register_module(name="gated_interpolation")
class GatedInterpolation(nn.Module):
    """Injects ``input`` into ``state`` via ``g * state + (1 - g) * input``."""

    input_ports = (
        PortSpec("state", ("B", "T", "D"), "floating"),
        PortSpec("input", ("B", "T", "D"), "floating"),
    )
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, bias: bool = True) -> None:
        """Initialize gate projection from ``2 * model_dim`` to ``model_dim``."""
        super().__init__()
        if model_dim <= 0:
            raise ConfigSchemaError(f"GatedInterpolation model_dim must be positive, got {model_dim}.")
        self.model_dim = model_dim
        self.gate_proj = nn.Linear(2 * model_dim, model_dim, bias=bias)

    def compute_gate(self, state: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
        """Compute element-wise gate ``g = sigmoid(W_g [state, input])`` in ``(0, 1)``."""
        if state.shape != input.shape:
            raise ShapeMismatchError(
                f"GatedInterpolation requires matching shapes, got {tuple(state.shape)} and {tuple(input.shape)}."
            )
        joined = torch.cat([state, input], dim=-1)  # [B, T, 2*D]
        logits = self.gate_proj(joined)  # [B, T, D]
        return torch.sigmoid(logits)  # [B, T, D]

    def forward(self, state: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
        """Interpolate ``state`` and ``input`` using ``compute_gate(state, input)``."""
        gate = self.compute_gate(state, input)  # [B, T, D]
        return gate * state + (1.0 - gate) * input  # [B, T, D]
