"""Port-annotated LayerNorm leaf layer for Section 9.3 node graphs."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LAYERS


@LAYERS.register_module(name="layer_norm")
class LayerNormLayer(nn.LayerNorm):
    """Applies layer normalization over the trailing token dimension."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, model_dim: int, eps: float = 1e-5) -> None:
        """Initialize layer normalization with ``model_dim`` and ``eps``."""
        if model_dim <= 0:
            raise ConfigSchemaError(f"LayerNormLayer model_dim must be positive, got {model_dim}.")
        if eps <= 0:
            raise ConfigSchemaError(f"LayerNormLayer eps must be positive, got {eps}.")
        super().__init__(model_dim, eps=eps)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Normalize ``tokens`` of shape ``(B, T, D)`` across the last dimension."""
        return super().forward(tokens)  # [B, T, D]
