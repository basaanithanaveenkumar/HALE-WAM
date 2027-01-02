"""Weighted sum composite loss node for Section 9.3 YAML training recipes."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn

from Navik_VLA.core.errors import ConfigSchemaError, MissingInputError, UnexpectedInputError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LOSSES


@LOSSES.register_module(name="weighted_sum")
class WeightedSumLoss(nn.Module):
    """Combines named scalar loss terms according to fixed ``weights``."""

    input_ports = (PortSpec("terms", (), "floating", variadic=True),)
    output_ports = (PortSpec("output", (), "floating"),)

    def __init__(self, weights: Mapping[str, float]) -> None:
        """Store per-term scalar weights mapping term name to float multiplier."""
        super().__init__()
        if not weights:
            raise ConfigSchemaError("WeightedSumLoss requires at least one weight entry.")
        self.weights = {str(name): float(weight) for name, weight in weights.items()}

    def forward(self, **terms: torch.Tensor) -> torch.Tensor:
        """Return the weighted sum of all configured scalar loss ``terms``."""
        expected = set(self.weights.keys())
        received = set(terms.keys())
        missing = sorted(expected - received)
        if missing:
            raise MissingInputError(f"WeightedSumLoss missing required loss terms: {missing}.")
        extra = sorted(received - expected)
        if extra:
            raise UnexpectedInputError(f"WeightedSumLoss received unexpected loss terms: {extra}.")
        total: torch.Tensor | None = None
        for name, weight in self.weights.items():
            scaled = weight * terms[name]  # []
            total = scaled if total is None else total + scaled  # []
        assert total is not None
        return total  # []
