"""Turning depth disagreements into a loss: a dead zone, then a Huber curve."""

from __future__ import annotations

import torch
from torch.nn import functional


def residual_penalty(residual: torch.Tensor, tolerance: float, delta: float) -> torch.Tensor:
    """``|r|`` below ``tolerance`` costs nothing (the arm never lands exactly where it is told:
    the measured gap is about 1 cm); beyond it, Huber with ``delta``. Residuals are in metres and
    the result in centimetres squared, so the term is not vanishingly small next to the others."""
    excess = (residual.abs() - tolerance).clamp(min=0.0) * 100.0  # centimetres
    return functional.huber_loss(
        excess, torch.zeros_like(excess), delta=delta * 100.0, reduction="none"
    )
