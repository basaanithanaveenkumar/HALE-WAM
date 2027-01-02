"""Unit tests for MotionWeightedLoss and its LOSSES registry entry."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from Navik_VLA.core.registry import LOSSES
from Navik_VLA.losses import MotionWeightedLoss


def test_motion_weighted_loss_registered() -> None:
    """MotionWeightedLoss is registered in LOSSES under 'motion_weighted_loss'."""
    assert LOSSES.get("motion_weighted_loss") is MotionWeightedLoss


def test_zero_alpha_matches_standard_losses() -> None:
    """With alpha=0.0, MotionWeightedLoss matches unweighted F.l1_loss and F.mse_loss."""
    torch.manual_seed(0)
    pred = torch.randn(2, 3, 8, 8)
    target = torch.randn(2, 3, 8, 8)
    anchor = torch.randn(2, 3, 8, 8)

    l1 = MotionWeightedLoss(alpha=0.0, tau=0.15, mode="l1")(pred, target, anchor)
    mse = MotionWeightedLoss(alpha=0.0, tau=0.15, mode="mse")(pred, target, anchor)

    assert torch.allclose(l1, F.l1_loss(pred, target), atol=1e-6)
    assert torch.allclose(mse, F.mse_loss(pred, target), atol=1e-6)


def test_foreground_pixel_receives_stronger_gradient() -> None:
    """A pixel moving by >= tau gets (1 + alpha)x the gradient of a static background pixel."""
    alpha = 4.0
    anchor = torch.zeros(1, 1, 1, 2)
    target = torch.tensor([[[[0.0, 1.0]]]])  # pixel 0 static, pixel 1 moving
    pred = torch.tensor([[[[0.5, 0.5]]]], requires_grad=True)

    loss = MotionWeightedLoss(alpha=alpha, tau=0.2, mode="l1")(pred, target, anchor)
    loss.backward()

    assert pred.grad is not None
    grad_static = float(pred.grad[0, 0, 0, 0].abs().item())
    grad_moving = float(pred.grad[0, 0, 0, 1].abs().item())
    assert grad_moving / grad_static == pytest.approx(1.0 + alpha, rel=1e-5)


def test_invalid_parameters_raise_value_error() -> None:
    """Invalid alpha, tau, or mode raise ValueError."""
    with pytest.raises(ValueError, match="alpha"):
        MotionWeightedLoss(alpha=-0.1)
    with pytest.raises(ValueError, match="tau"):
        MotionWeightedLoss(tau=0.0)
    with pytest.raises(ValueError, match="mode"):
        MotionWeightedLoss(mode="huber")  # type: ignore[arg-type]
