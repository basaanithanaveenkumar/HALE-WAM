"""Tests for ModelEMA shadow tracking, warmup decay, apply context, and checkpointing.

Covers Spec B requirement 2:
- ``ModelEMA(model, decay=0.9, device="cpu")`` stores shadow tensors on CPU.
- Bias-corrected warmup update matches ``d = min(decay, (1 + u) / (10 + u))`` and
  ``shadow = d * shadow + (1 - d) * param``.
- ``apply(model)`` temporarily swaps EMA weights in and restores originals even on exception.
- ``ema_state_dict(model)`` returns shadow-merged dict on shadow device without mutating ``model``.
- ``state_dict()`` / ``load_state_dict()`` round-trip accurately.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.training.model_ema import ModelEMA


class _TinyModel(nn.Module):
    """Minimal CPU model with trainable params, a frozen param, and a buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        self.bias = nn.Parameter(torch.tensor([0.5, -0.5]))
        self.frozen = nn.Parameter(torch.tensor([10.0, 20.0]), requires_grad=False)
        self.register_buffer("step_buf", torch.tensor([7.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight + self.bias


def test_shadow_tensors_stored_on_cpu_device() -> None:
    """Spec B.2: ModelEMA(..., decay=0.9, device='cpu') keeps shadow tensors on CPU."""
    torch.manual_seed(0)
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.9, device="cpu")

    state = ema.ema_state_dict(model)
    assert state["weight"].device.type == "cpu"
    assert state["bias"].device.type == "cpu"
    assert state["frozen"].device.type == "cpu"
    assert state["step_buf"].device.type == "cpu"

    ema_state = ema.state_dict()
    for val in ema_state.values():
        if isinstance(val, torch.Tensor):
            assert val.device.type == "cpu"
        elif isinstance(val, dict):
            for inner in val.values():
                if isinstance(inner, torch.Tensor):
                    assert inner.device.type == "cpu"


def test_warmup_update_matches_exact_bias_corrected_formula() -> None:
    """Spec B.2: d = min(decay, (1 + u) / (10 + u)), shadow = d * shadow + (1 - d) * param."""
    torch.manual_seed(1)
    decay = 0.9
    model = _TinyModel()
    ema = ModelEMA(model, decay=decay, device="cpu")

    expected_weight = model.weight.detach().clone()
    expected_bias = model.bias.detach().clone()

    # Step across warmup (u = 0..100 so min(decay, (1+u)/(10+u)) transitions from warmup to decay)
    deltas = [
        torch.tensor([[2.0, -1.0], [0.5, 1.5]]),
        torch.tensor([[-3.0, 0.25], [1.0, -2.0]]),
        torch.tensor([[0.1, 0.2], [0.3, 0.4]]),
        torch.tensor([[5.0, -4.0], [-2.0, 3.0]]),
    ]
    for step, delta in enumerate(deltas):
        with torch.no_grad():
            model.weight.add_(delta)
            model.bias.add_(delta[0])

        # ModelEMA.update() increments update counter before calling _effective_decay() (1-indexed).
        u = step + 1
        d = min(decay, (1 + u) / (10 + u))
        expected_weight = d * expected_weight + (1.0 - d) * model.weight.detach()
        expected_bias = d * expected_bias + (1.0 - d) * model.bias.detach()

        ema.update(model)
        merged = ema.ema_state_dict(model)
        torch.testing.assert_close(merged["weight"], expected_weight, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(merged["bias"], expected_bias, atol=1e-6, rtol=1e-6)

    # Frozen parameter and buffer must match the live model unchanged
    torch.testing.assert_close(merged["frozen"], model.frozen.detach())
    torch.testing.assert_close(merged["step_buf"], model.step_buf.detach())


def test_default_device_none_shares_frozen_param_storage() -> None:
    """Spec B.2: device=None keeps shadow on model device and reuses frozen param storage."""
    torch.manual_seed(5)
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.9)  # default device=None

    with torch.no_grad():
        model.weight.add_(1.5)
    ema.update(model)

    merged = ema.ema_state_dict(model)
    assert merged["weight"].device == model.weight.device
    # Frozen non-shadow parameter must share underlying storage (no redundant clone).
    assert merged["frozen"].data_ptr() == model.frozen.data_ptr()
    assert merged["step_buf"].data_ptr() == model.step_buf.data_ptr()


def test_effective_decay_clamps_at_target_decay_after_warmup() -> None:
    """Spec B.2: _effective_decay() caps at configured decay once warmup surpasses it."""
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.5, device="cpu")

    # u = 0 -> min(0.5, 1/10) = 0.1
    assert ema._effective_decay() == pytest.approx(0.1)
    for u in range(15):
        expected = min(0.5, (1 + u) / (10 + u))
        assert ema._effective_decay() == pytest.approx(expected)
        ema.update(model)
    assert ema._effective_decay() == pytest.approx(0.5)


def test_apply_swaps_and_restores_weights_normally_and_on_exception() -> None:
    """Spec B.2: apply(model) swaps EMA weights in and restores originals even on exception."""
    torch.manual_seed(2)
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.9, device="cpu")

    with torch.no_grad():
        model.weight.fill_(10.0)
        model.bias.fill_(2.0)
    ema.update(model)

    orig_weight = model.weight.detach().clone()
    orig_bias = model.bias.detach().clone()
    ema_sd = ema.ema_state_dict(model)
    assert not torch.allclose(orig_weight, ema_sd["weight"])

    # Normal exit
    with ema.apply(model):
        torch.testing.assert_close(model.weight.detach(), ema_sd["weight"])
        torch.testing.assert_close(model.bias.detach(), ema_sd["bias"])
    torch.testing.assert_close(model.weight.detach(), orig_weight)
    torch.testing.assert_close(model.bias.detach(), orig_bias)

    # Exception exit must still restore original weights
    with pytest.raises(RuntimeError, match="boom"):
        with ema.apply(model):
            torch.testing.assert_close(model.weight.detach(), ema_sd["weight"])
            raise RuntimeError("boom")

    torch.testing.assert_close(model.weight.detach(), orig_weight)
    torch.testing.assert_close(model.bias.detach(), orig_bias)


def test_ema_state_dict_does_not_mutate_model() -> None:
    """Spec B.2: ema_state_dict(model) returns shadow-merged dict without mutating model."""
    torch.manual_seed(3)
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.9, device="cpu")

    with torch.no_grad():
        model.weight.add_(5.0)
    ema.update(model)

    live_weight_before = model.weight.detach().clone()
    live_bias_before = model.bias.detach().clone()

    merged = ema.ema_state_dict(model)

    assert not torch.allclose(merged["weight"], live_weight_before)
    torch.testing.assert_close(model.weight.detach(), live_weight_before)
    torch.testing.assert_close(model.bias.detach(), live_bias_before)
    assert merged["weight"].device.type == "cpu"

    # Mutating returned tensor must not mutate live model or future ema_state_dict calls
    merged_copy = merged["weight"].clone()
    merged["weight"].zero_()
    torch.testing.assert_close(model.weight.detach(), live_weight_before)
    torch.testing.assert_close(ema.ema_state_dict(model)["weight"], merged_copy)


def test_state_dict_load_state_dict_round_trip() -> None:
    """Spec B.2: state_dict() and load_state_dict() round-trip shadow weights and step count."""
    torch.manual_seed(4)
    model = _TinyModel()
    ema_src = ModelEMA(model, decay=0.9, device="cpu")

    for step in range(3):
        with torch.no_grad():
            model.weight.add_(float(step + 1))
            model.bias.add_(float(step + 0.5))
        ema_src.update(model)

    expected_decay = ema_src._effective_decay()
    expected_merged = ema_src.ema_state_dict(model)
    saved = ema_src.state_dict()
    assert isinstance(saved["shadow"], dict)
    saved_shadow_snapshot = {
        k: v.clone() for k, v in saved["shadow"].items() if isinstance(v, torch.Tensor)
    }

    # Mutating ema_src after calling state_dict() must not mutate the saved snapshot in-place.
    with torch.no_grad():
        model.weight.add_(50.0)
        model.bias.add_(-25.0)
    ema_src.update(model)
    for key, snap in saved_shadow_snapshot.items():
        torch.testing.assert_close(saved["shadow"][key], snap, atol=0.0, rtol=0.0)

    # Load into a fresh EMA instance built on a freshly initialized model
    fresh_model = _TinyModel()
    with torch.no_grad():
        fresh_model.weight.fill_(-99.0)
        fresh_model.bias.fill_(-99.0)
    ema_dst = ModelEMA(fresh_model, decay=0.9, device="cpu")
    ema_dst.load_state_dict(saved)

    assert ema_dst._effective_decay() == pytest.approx(expected_decay)
    restored_merged = ema_dst.ema_state_dict(fresh_model)
    torch.testing.assert_close(restored_merged["weight"], expected_merged["weight"])
    torch.testing.assert_close(restored_merged["bias"], expected_merged["bias"])

    # Subsequent identical update should progress identically from the restored state
    ema_ref = ModelEMA(model, decay=0.9, device="cpu")
    ema_ref.load_state_dict(saved)
    with torch.no_grad():
        model.weight.copy_(torch.full_like(model.weight, 3.5))
        model.bias.copy_(torch.full_like(model.bias, -1.5))
        fresh_model.weight.copy_(model.weight)
        fresh_model.bias.copy_(model.bias)
    ema_ref.update(model)
    ema_dst.update(fresh_model)
    torch.testing.assert_close(
        ema_dst.ema_state_dict(fresh_model)["weight"],
        ema_ref.ema_state_dict(model)["weight"],
    )


@pytest.mark.parametrize("bad_decay", [-0.1, 1.0, 1.5])
def test_invalid_decay_raises_config_error(bad_decay: float) -> None:
    """Edge case: decay outside [0, 1) raises NavikVLAConfigError."""
    model = _TinyModel()
    with pytest.raises(NavikVLAConfigError):
        ModelEMA(model, decay=bad_decay, device="cpu")


def test_decay_zero_tracks_latest_parameters_after_warmup() -> None:
    """Edge case: decay=0.0 sets d=0.0 so shadow equals the latest parameter."""
    model = _TinyModel()
    ema = ModelEMA(model, decay=0.0, device="cpu")

    with torch.no_grad():
        model.weight.fill_(3.25)
    ema.update(model)

    torch.testing.assert_close(ema.ema_state_dict(model)["weight"], model.weight.detach())


def test_deterministic_with_fixed_seed() -> None:
    """Determinism: identical seeds and updates yield identical EMA states."""
    outputs = []
    for _ in range(2):
        torch.manual_seed(123)
        model = _TinyModel()
        ema = ModelEMA(model, decay=0.9, device="cpu")
        with torch.no_grad():
            model.weight.add_(torch.randn_like(model.weight))
        ema.update(model)
        outputs.append(ema.ema_state_dict(model)["weight"])

    torch.testing.assert_close(outputs[0], outputs[1], atol=0.0, rtol=0.0)
