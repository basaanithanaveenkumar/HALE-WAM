"""Final sequence normalization block for Section 9.3 sequential models."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import BLOCKS


@BLOCKS.register_module(name="output_norm")
class OutputNormBlock(nn.Module):
    """Applies LayerNorm over the final token dimension.

    Args:
        model_dim: Token feature dimension to normalize.
        eps: Numerical stability epsilon passed to ``nn.LayerNorm``.
        elementwise_affine: Whether to learn per-feature scale and bias parameters.
    """

    input_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)
    output_ports = (PortSpec("tokens", ("B", "T", "D"), "floating"),)

    def __init__(
        self,
        model_dim: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(model_dim, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Normalize ``tokens [B, T, D]`` and return ``[B, T, D]``."""
        return self.norm(tokens)  # [B, T, D]
