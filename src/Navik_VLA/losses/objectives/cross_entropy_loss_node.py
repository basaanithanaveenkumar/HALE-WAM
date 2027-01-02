"""Port-annotated cross-entropy loss node for Section 9.3 YAML training recipes."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from Navik_VLA.core.errors import ShapeMismatchError
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import LOSSES


@LOSSES.register_module(name="cross_entropy")
class CrossEntropyLossNode(nn.Module):
    """Computes token cross-entropy between ``logits`` and integer ``labels``."""

    input_ports = (
        PortSpec("logits", ("...", "V"), "floating"),
        PortSpec("labels", ("...",), "int64"),
    )
    output_ports = (PortSpec("output", (), "floating"),)

    def __init__(self, ignore_index: int = -100) -> None:
        """Initialize cross-entropy loss with ``ignore_index``."""
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Return scalar cross-entropy loss ignoring ``self.ignore_index``."""
        if logits.ndim < 2:
            raise ShapeMismatchError(
                f"CrossEntropyLossNode expects logits with rank >= 2, got shape {tuple(logits.shape)}."
            )
        if logits.shape[:-1] != labels.shape:
            raise ShapeMismatchError(
                f"CrossEntropyLossNode leading dims mismatch: logits {tuple(logits.shape[:-1])} vs labels {tuple(labels.shape)}."
            )
        flat_logits = logits.reshape(-1, logits.shape[-1])  # [N, V]
        flat_labels = labels.reshape(-1)  # [N]
        return F.cross_entropy(flat_logits, flat_labels, ignore_index=self.ignore_index)  # []
