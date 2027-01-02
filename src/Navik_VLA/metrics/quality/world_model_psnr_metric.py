"""Peak signal-to-noise ratio (PSNR) metric for world-model frame predictions."""

from __future__ import annotations

import math

import torch

from Navik_VLA.core.errors import ConfigSchemaError, ShapeMismatchError
from Navik_VLA.core.interfaces.metric import Metric
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import METRICS


@METRICS.register_module(name="world_model_psnr")
class WorldModelPsnrMetric(Metric):
    """Accumulates mean squared error and reports PSNR in decibels."""

    name: str = "world_model_psnr"
    input_ports = (
        PortSpec("prediction", ("...",), "floating"),
        PortSpec("target", ("...",), "floating"),
    )
    output_ports = (PortSpec("psnr", (), "floating"),)

    def __init__(self, max_val: float = 1.0, eps: float = 1e-8) -> None:
        """Configure peak signal value ``max_val`` and numerical stability floor ``eps``."""
        if max_val <= 0.0:
            raise ConfigSchemaError(f"WorldModelPsnrMetric max_val must be > 0, got {max_val}.")
        if eps <= 0.0:
            raise ConfigSchemaError(f"WorldModelPsnrMetric eps must be > 0, got {eps}.")
        self.max_val = float(max_val)
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        """Clear accumulated squared-error sum and element count."""
        self._sum_sq_err: float = 0.0
        self._count: int = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate squared error statistics for a batch of predictions and targets."""
        if prediction.shape != target.shape:
            raise ShapeMismatchError(
                f"WorldModelPsnrMetric requires matching shapes, got {tuple(prediction.shape)} and {tuple(target.shape)}."
            )
        diff = prediction.detach().float() - target.detach().float()  # [...]
        sq_err = diff.pow(2)  # [...]
        self._sum_sq_err += float(sq_err.sum().item())
        self._count += int(prediction.numel())

    def compute(self) -> dict[str, float]:
        """Return ``{"psnr": value}`` computed over all accumulated batches."""
        mse = self._sum_sq_err / self._count if self._count > 0 else 0.0
        psnr = 10.0 * math.log10((self.max_val ** 2) / (mse + self.eps))
        return {"psnr": float(psnr)}
