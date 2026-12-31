"""Tests for Truncated Importance Sampling (TIS) mismatch correction."""
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.tis.tis_config import TISConfig
from Halo_VLA.rl.algorithms.tis.tis_importance_corrector import (
    TISImportanceCorrector,
)
from Halo_VLA.rl.algorithms.tis.train_infer_mismatch_tracker import (
    TrainInferMismatchTracker,
)
from Halo_VLA.rl.registry import ALGORITHMS


def test_tis_config_bounds_validation() -> None:
    """TISConfig enforces truncation_cap >= 1.0 and 0 < lower_cap <= 1.0."""
    cfg = TISConfig(truncation_cap=1.0, lower_cap=1.0, two_sided=True)
    assert cfg.truncation_cap == 1.0
    assert cfg.lower_cap == 1.0

    with pytest.raises(ValidationError):
        TISConfig(truncation_cap=0.9)

    with pytest.raises(ValidationError):
        TISConfig(lower_cap=0.0)

    with pytest.raises(ValidationError):
        TISConfig(lower_cap=1.1)

    with pytest.raises(ValidationError):
        TISConfig(seq_rejection_ratio=1.0)

    with pytest.raises(ValidationError):
        TISConfig(kl_alert_threshold=0.0)


def test_tis_registry() -> None:
    """TISImportanceCorrector is registered under 'tis' in ALGORITHMS."""
    assert ALGORITHMS.get("tis") is TISImportanceCorrector


@pytest.mark.parametrize("shape", [(8,), (4, 6)])
def test_tis_exact_identity_when_log_probs_match(shape: tuple[int, ...]) -> None:
    """When log_prob_train == log_prob_infer, mean_ratio == 1.0 and mismatch_kl == 0.0."""
    torch.manual_seed(0)
    corrector = TISImportanceCorrector(TISConfig())
    lp = torch.randn(*shape)
    adv = torch.randn(*shape)

    out = corrector.compute_loss(lp, lp.clone(), adv)

    assert torch.isclose(out["mean_ratio"], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(out["mismatch_kl"], torch.tensor(0.0), atol=1e-6)
    assert torch.isfinite(out["loss"])


def test_tis_one_sided_and_two_sided_clamping() -> None:
    """One-sided clamps upper ratio; two-sided clamps both upper and lower ratios."""
    cfg_one = TISConfig(
        truncation_cap=2.0,
        lower_cap=0.5,
        two_sided=False,
        seq_rejection_ratio=1000.0,
    )
    cfg_two = TISConfig(
        truncation_cap=2.0,
        lower_cap=0.5,
        two_sided=True,
        seq_rejection_ratio=1000.0,
    )
    one = TISImportanceCorrector(cfg_one)
    two = TISImportanceCorrector(cfg_two)

    lp_infer = torch.zeros(4)
    adv = torch.ones(4)

    # High ratio: exp(5) >> 2.0 -> clamped to 2.0 in both modes
    lp_high = torch.full((4,), 5.0)
    out_one_hi = one.compute_loss(lp_infer, lp_high, adv)
    out_two_hi = two.compute_loss(lp_infer, lp_high, adv)
    expected_hi_loss = torch.tensor(-(2.0 * 5.0 * 1.0))
    assert torch.isclose(out_one_hi["loss"], expected_hi_loss, atol=1e-5)
    assert torch.isclose(out_two_hi["loss"], expected_hi_loss, atol=1e-5)
    assert torch.isclose(out_one_hi["truncated_frac"], torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(out_two_hi["truncated_frac"], torch.tensor(1.0), atol=1e-6)
    assert out_one_hi["mean_ratio"].item() > 100.0

    # Low ratio: exp(-5) << 0.5 -> unclamped in one-sided, clamped to 0.5 in two-sided
    lp_low = torch.full((4,), -5.0)
    out_one_lo = one.compute_loss(lp_infer, lp_low, adv)
    out_two_lo = two.compute_loss(lp_infer, lp_low, adv)
    expected_one_lo_loss = -(torch.exp(torch.tensor(-5.0)) * (-5.0))
    expected_two_lo_loss = torch.tensor(-(0.5 * (-5.0) * 1.0))
    assert torch.isclose(out_one_lo["loss"], expected_one_lo_loss, atol=1e-5)
    assert torch.isclose(out_two_lo["loss"], expected_two_lo_loss, atol=1e-5)
    assert torch.isclose(out_one_lo["truncated_frac"], torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(out_two_lo["truncated_frac"], torch.tensor(1.0), atol=1e-6)


def test_tis_sequence_rejection() -> None:
    """Sequences whose ratio exceeds seq_rejection_ratio are rejected from the loss."""
    cfg = TISConfig(truncation_cap=2.0, seq_rejection_ratio=4.0)
    corrector = TISImportanceCorrector(cfg)

    lp_infer = torch.zeros(2, 4)
    lp_train = torch.zeros(2, 4)
    lp_train[1] = 3.0  # exp(3) ~ 20.1 > 4.0 -> rejected
    adv = torch.tensor([[1.0, 1.0, 1.0, 1.0], [100.0, 100.0, 100.0, 100.0]])

    out_with_bad = corrector.compute_loss(lp_infer, lp_train, adv)
    out_clean_only = corrector.compute_loss(lp_infer[:1], lp_train[:1], adv[:1])

    assert torch.isfinite(out_with_bad["loss"])
    assert torch.isclose(out_with_bad["loss"], out_clean_only["loss"], atol=1e-5)


def test_tis_masks_and_gradient_flow() -> None:
    """Supports [B, T] masks and propagates finite gradients to log_prob_train."""
    torch.manual_seed(4)
    corrector = TISImportanceCorrector(TISConfig())
    lp_infer = torch.randn(3, 5)
    lp_train = (lp_infer + 0.1 * torch.randn(3, 5)).detach().requires_grad_(True)
    adv = torch.randn(3, 5)
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )

    out = corrector.compute_loss(lp_infer, lp_train, adv, mask=mask)
    out["loss"].backward()

    assert lp_train.grad is not None
    assert torch.isfinite(lp_train.grad).all()
    assert torch.allclose(lp_train.grad[mask == 0.0], torch.zeros_like(lp_train.grad[mask == 0.0]))
    assert lp_train.grad[mask == 1.0].abs().sum().item() > 0.0


def test_train_infer_mismatch_tracker_alerts_and_summary() -> None:
    """Tracker records running stats, triggers KL alerts, and resets cleanly."""
    cfg = TISConfig(kl_alert_threshold=0.05)
    tracker = TrainInferMismatchTracker(cfg)

    lp_zero = torch.zeros(4, 3)
    step1 = tracker.update(lp_zero, lp_zero)
    assert isinstance(step1, dict)

    step2 = tracker.update(lp_zero, torch.full((4, 3), 2.0))
    assert isinstance(step2, dict)

    summary = tracker.summary()
    assert isinstance(summary, dict)
    alert_keys = [k for k in summary if "alert" in k.lower()]
    assert alert_keys, f"Expected an alert count key in {summary}"
    assert summary[alert_keys[0]] >= 1.0

    tracker.reset()
    after_reset = tracker.summary()
    assert after_reset[alert_keys[0]] == 0.0
