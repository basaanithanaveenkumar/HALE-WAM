"""Unit tests for ActionHorizonErrorMetric from the public interface specification."""

import math

import pytest
import torch

import Navik_VLA.metrics as metrics_pkg
from Navik_VLA.core.registry import METRICS
from Navik_VLA.metrics.quality.action_horizon_error_metric import ActionHorizonErrorMetric


def test_registration_inheritance_and_name() -> None:
    """Spec 1: ActionHorizonErrorMetric registers primary + alias names and inherits base."""
    assert hasattr(metrics_pkg, "__file__")
    assert METRICS.get("next_action_prediction_error") is ActionHorizonErrorMetric
    assert METRICS.get("action_horizon_error") is ActionHorizonErrorMetric
    base_names = [cls.__name__ for cls in ActionHorizonErrorMetric.__mro__[1:]]
    assert "RoboticsMetricBase" in base_names
    assert ActionHorizonErrorMetric.name == "next_action_prediction_error"
    metric = ActionHorizonErrorMetric(action_dim=4)
    assert metric.name == "next_action_prediction_error"


@pytest.mark.parametrize(
    ("action_dim", "prediction_horizon_seconds", "horizons_seconds"),
    [
        (0, 3.0, (1.0, 2.0, 3.0)),
        (-4, 3.0, (1.0, 2.0, 3.0)),
        (4, 0.0, (1.0, 2.0, 3.0)),
        (4, -3.0, (1.0, 2.0, 3.0)),
        (4, 3.0, ()),
        (4, 3.0, (1.0, 0.0, 3.0)),
        (4, 3.0, (-1.0, 2.0)),
    ],
)
def test_init_invalid_arguments_raise_value_error(
    action_dim: int, prediction_horizon_seconds: float, horizons_seconds: tuple[float, ...]
) -> None:
    """Spec 1: __init__ rejects non-positive action_dim, prediction_horizon, or horizons."""
    with pytest.raises(ValueError):
        ActionHorizonErrorMetric(action_dim, prediction_horizon_seconds, horizons_seconds)


def test_steps_for_horizon_formula_clamping_and_errors() -> None:
    """Spec 1: steps_for_horizon rounds and clamps to [1, chunk_steps] and rejects < 1."""
    metric = ActionHorizonErrorMetric(action_dim=4, prediction_horizon_seconds=3.0)
    assert metric.steps_for_horizon(chunk_steps=6, horizon_seconds=1.0) == 2
    assert metric.steps_for_horizon(chunk_steps=6, horizon_seconds=2.0) == 4
    assert metric.steps_for_horizon(chunk_steps=6, horizon_seconds=3.0) == 6
    assert metric.steps_for_horizon(chunk_steps=5, horizon_seconds=1.0) == 2
    assert metric.steps_for_horizon(chunk_steps=6, horizon_seconds=0.01) == 1
    assert metric.steps_for_horizon(chunk_steps=6, horizon_seconds=10.0) == 6
    with pytest.raises(ValueError):
        metric.steps_for_horizon(chunk_steps=0, horizon_seconds=1.0)
    with pytest.raises(ValueError):
        metric.steps_for_horizon(chunk_steps=-3, horizon_seconds=1.0)


def test_update_shape_and_dimension_mismatches_raise_value_error() -> None:
    """Spec 1: update validates [B, T, D] pred/target, [B, T] mask, and [D]/[B, D] dim mask."""
    metric = ActionHorizonErrorMetric(action_dim=4)
    valid = torch.zeros(2, 6, 4, dtype=torch.float32)
    invalid_calls: list[dict[str, torch.Tensor]] = [
        {"pred": torch.zeros(2, 4), "target": torch.zeros(2, 4)},
        {"pred": valid, "target": torch.zeros(2, 5, 4)},
        {"pred": torch.zeros(2, 6, 5), "target": torch.zeros(2, 6, 5)},
        {"pred": torch.zeros(2, 0, 4), "target": torch.zeros(2, 0, 4)},
        {"pred": valid, "target": valid, "mask": torch.ones(2, 5, dtype=torch.bool)},
        {"pred": valid, "target": valid, "mask": torch.ones(2, 6, 4, dtype=torch.bool)},
        {"pred": valid, "target": valid, "action_dim_mask": torch.ones(5, dtype=torch.bool)},
        {"pred": valid, "target": valid, "action_dim_mask": torch.ones(3, 4, dtype=torch.bool)},
        {"pred": valid, "target": valid, "action_dim_mask": torch.ones(2, 6, 4, dtype=torch.bool)},
    ]
    for kwargs in invalid_calls:
        with pytest.raises(ValueError):
            metric.update(**kwargs)


def test_hand_worked_varying_horizon_l1_and_rmse() -> None:
    """Spec 1: compute() matches hand-worked L1 and RMSE across 0-1s, 1-2s, and 2-3s."""
    torch.manual_seed(7)
    metric = ActionHorizonErrorMetric(
        action_dim=4, prediction_horizon_seconds=3.0, horizons_seconds=(1.0, 2.0, 3.0)
    )
    target = torch.randn(2, 6, 4, dtype=torch.float32)
    offset = torch.empty(2, 6, 4, dtype=torch.float32)
    offset[:, 0:2, :] = torch.tensor([1.0, -1.0, 1.0, -1.0])
    offset[:, 2:4, :] = torch.tensor([3.0, -3.0, 3.0, -3.0])
    offset[:, 4:6, :] = torch.tensor([5.0, -5.0, 5.0, -5.0])
    metric.update(target + offset, target)
    res = metric.compute()
    expected = {
        "next_action_prediction_error_l1_0_1s": 1.0,
        "next_action_prediction_error_rmse_0_1s": 1.0,
        "next_action_prediction_error_l1_0_2s": 2.0,
        "next_action_prediction_error_rmse_0_2s": math.sqrt(5.0),
        "next_action_prediction_error_l1_0_3s": 3.0,
        "next_action_prediction_error_rmse_0_3s": math.sqrt(70.0 / 6.0),
    }
    assert set(res.keys()) == set(expected.keys())
    assert all(isinstance(val, float) for val in res.values())
    # 1e-5 rel/abs tolerance accounts for float32 (target + offset) - target rounding.
    assert res == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_timestep_mask_zeros_out_padded_steps() -> None:
    """Spec 1: mask [B, T] excludes padded timesteps from both numerator and count."""
    torch.manual_seed(13)
    metric = ActionHorizonErrorMetric(action_dim=4, prediction_horizon_seconds=3.0)
    target = torch.randn(2, 6, 4, dtype=torch.float32)
    offset = torch.zeros(2, 6, 4, dtype=torch.float32)
    offset[0, 0:2, :] = 1.0
    offset[0, 2:4, :] = 3.0
    offset[0, 4:6, :] = 5.0
    offset[1, 0:2, :] = -1.0
    offset[1, 2:6, :] = 500.0
    mask = torch.tensor([[True] * 6, [True, True, False, False, False, False]])
    metric.update(target + offset, target, mask=mask)
    res_bool = metric.compute()
    expected = {
        "next_action_prediction_error_l1_0_1s": 1.0,
        "next_action_prediction_error_rmse_0_1s": 1.0,
        "next_action_prediction_error_l1_0_2s": 5.0 / 3.0,
        "next_action_prediction_error_rmse_0_2s": math.sqrt(11.0 / 3.0),
        "next_action_prediction_error_l1_0_3s": 2.5,
        "next_action_prediction_error_rmse_0_3s": 3.0,
    }
    # 1e-5 tolerance for float32 accumulation over unmasked steps.
    assert res_bool == pytest.approx(expected, rel=1e-5, abs=1e-5)
    metric.reset()
    metric.update(target + offset, target, mask=mask.to(torch.float32))
    assert metric.compute() == pytest.approx(res_bool, rel=1e-6, abs=1e-6)


def test_action_dim_mask_zeros_out_padded_embodiment_dims() -> None:
    """Spec 1: action_dim_mask ([70] and [B, 70]) isolates 20 active dims out of 70."""
    torch.manual_seed(19)
    metric = ActionHorizonErrorMetric(action_dim=70, prediction_horizon_seconds=3.0)
    target = torch.randn(2, 6, 70, dtype=torch.float32)
    dim_mask_1d = torch.zeros(70, dtype=torch.bool)
    dim_mask_1d[:20] = True
    offset_1d = torch.full((2, 6, 70), 250.0, dtype=torch.float32)
    offset_1d[:, 0:2, :20] = 0.5
    offset_1d[:, 2:4, :20] = -1.5
    offset_1d[:, 4:6, :20] = 2.5
    metric.update(target + offset_1d, target, action_dim_mask=dim_mask_1d)
    expected_1d = {
        "next_action_prediction_error_l1_0_1s": 0.5,
        "next_action_prediction_error_rmse_0_1s": 0.5,
        "next_action_prediction_error_l1_0_2s": 1.0,
        "next_action_prediction_error_rmse_0_2s": math.sqrt(1.25),
        "next_action_prediction_error_l1_0_3s": 1.5,
        "next_action_prediction_error_rmse_0_3s": math.sqrt(8.75 / 3.0),
    }
    # 1e-5 tolerance for float32 reduction over 20 active dims.
    assert metric.compute() == pytest.approx(expected_1d, rel=1e-5, abs=1e-5)

    metric.reset()
    dim_mask_2d = torch.zeros(2, 70, dtype=torch.float32)
    dim_mask_2d[0, :20] = 1.0
    dim_mask_2d[1, 20:40] = 1.0
    offset_2d = torch.full((2, 6, 70), 400.0, dtype=torch.float32)
    offset_2d[0, :, :20] = 2.0
    offset_2d[1, :, 20:40] = -4.0
    metric.update(target + offset_2d, target, action_dim_mask=dim_mask_2d)
    res_2d = metric.compute()
    for horizon in (1, 2, 3):
        l1_key = f"next_action_prediction_error_l1_0_{horizon}s"
        rmse_key = f"next_action_prediction_error_rmse_0_{horizon}s"
        assert res_2d[l1_key] == pytest.approx(3.0, rel=1e-5, abs=1e-5)
        assert res_2d[rmse_key] == pytest.approx(math.sqrt(10.0), rel=1e-5, abs=1e-5)


def test_multi_batch_invariance_reset_and_custom_integer_horizons() -> None:
    """Spec 1: multi-batch updates match full batch, reset clears state, keys use 0_{int(h)}s."""
    torch.manual_seed(29)
    target = torch.randn(2, 8, 4, dtype=torch.float32)
    pred = target + torch.randn(2, 8, 4, dtype=torch.float32)
    full = ActionHorizonErrorMetric(
        action_dim=4, prediction_horizon_seconds=4.0, horizons_seconds=(1.0, 4.0)
    )
    full.update(pred, target)
    expected = full.compute()
    assert set(expected.keys()) == {
        "next_action_prediction_error_l1_0_1s",
        "next_action_prediction_error_rmse_0_1s",
        "next_action_prediction_error_l1_0_4s",
        "next_action_prediction_error_rmse_0_4s",
    }
    split = ActionHorizonErrorMetric(
        action_dim=4, prediction_horizon_seconds=4.0, horizons_seconds=(1.0, 4.0)
    )
    split.update(target + 99.0, target)
    split.reset()
    split.update(pred[:1], target[:1])
    split.update(pred[1:], target[1:])
    # 1e-6 tolerance for float32 associativity across two batch updates.
    assert split.compute() == pytest.approx(expected, rel=1e-5, abs=1e-6)
