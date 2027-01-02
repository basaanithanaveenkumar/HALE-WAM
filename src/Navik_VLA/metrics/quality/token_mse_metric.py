"""Port-annotated token MSE metric for Section 9.3 evaluation recipes."""

from __future__ import annotations

import torch

from Navik_VLA.core.errors import ShapeMismatchError
from Navik_VLA.core.interfaces.metric import Metric
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import METRICS


@METRICS.register_module(name="token_mse")
class TokenMseMetric(Metric):
    """Accumulates mean squared error between predicted and target tensors."""

    name: str = "token_mse"
    input_ports = (
        PortSpec("prediction", ("...",), "floating"),
        PortSpec("target", ("...",), "floating"),
    )
    output_ports = (PortSpec("mse", (), "floating"),)

    def __init__(self) -> None:
        """Initialize empty squared-error accumulators."""
        self.reset()

    def reset(self) -> None:
        """Clear accumulated squared-error sum and element count."""
        self._sum_sq_err: float = 0.0
        self._count: int = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate squared error statistics for one batch."""
        if prediction.shape != target.shape:
            raise ShapeMismatchError(
                f"TokenMseMetric requires matching shapes, got {tuple(prediction.shape)} and {tuple(target.shape)}."
            )
        diff = prediction.detach().float() - target.detach().float()  # [...]
        sq_err = diff.pow(2)  # [...]
        self._sum_sq_err += float(sq_err.sum().item())
        self._count += int(sq_err.numel())

    def compute(self) -> dict[str, float]:
        """Return ``{"mse": value}`` computed over all accumulated batches."""
        mse = self._sum_sq_err / self._count if self._count > 0 else 0.0
        return {"mse": mse}
