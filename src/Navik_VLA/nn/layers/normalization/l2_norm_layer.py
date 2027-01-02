"""Port-annotated L2 normalization leaf layer for Section 9.3 node graphs."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LAYERS


@LAYERS.register_module(name="l2_norm")
class L2NormLayer(nn.Module):
    """Applies scaled L2 normalization over the trailing token dimension."""

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(self, eps: float = 1e-6, scale: float = 1.0) -> None:
        """Initialize L2 normalization with numerical stabilizer ``eps`` and ``scale``."""
        super().__init__()
        if eps <= 0:
            raise ConfigSchemaError(f"L2NormLayer eps must be positive, got {eps}.")
        if scale <= 0:
            raise ConfigSchemaError(f"L2NormLayer scale must be positive, got {scale}.")
        self.eps = eps
        self.scale = scale

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return ``scale * tokens / sqrt(||tokens||_2^2 + eps)`` of shape ``(B, T, D)``."""
        norm = tokens.pow(2).sum(dim=-1, keepdim=True).add(self.eps).sqrt()  # [B, T, 1]
        unit = tokens / norm  # [B, T, D]
        return unit * self.scale  # [B, T, D]
