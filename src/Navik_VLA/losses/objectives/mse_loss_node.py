"""Port-annotated MSE loss node for Section 9.3 YAML training recipes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from Navik_VLA.core.errors import ShapeMismatchError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LOSSES


@LOSSES.register_module(name="mse")
class MseLossNode(nn.Module):
    """Computes mean squared error between ``prediction`` and ``target``."""

    input_ports = (
        PortSpec("prediction", ("...",), "floating"),
        PortSpec("target", ("...",), "floating"),
    )
    output_ports = (PortSpec("output", (), "floating"),)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return scalar MSE loss between ``prediction`` and ``target``."""
        if prediction.shape != target.shape:
            raise ShapeMismatchError(
                f"MseLossNode requires matching shapes, got {tuple(prediction.shape)} and {tuple(target.shape)}."
            )
        return F.mse_loss(prediction, target)  # []
