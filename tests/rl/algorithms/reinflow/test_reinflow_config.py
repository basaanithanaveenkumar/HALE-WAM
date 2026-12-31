"""Tests for ReinFlowConfig schema validation and YAML loading."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.reinflow.reinflow_config import ReinFlowConfig

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CONFIG_PATH = _REPO_ROOT / "configs" / "roboeval" / "reinflow.yaml"


def test_reinflow_config_defaults() -> None:
    """Default ReinFlowConfig values match documented hyperparameters."""
    cfg = ReinFlowConfig()

    assert cfg.workers == 4
    assert cfg.iterations == 40
    assert cfg.episodes_per_iteration == 8
    assert cfg.epochs == 3
    assert cfg.batch_size == 150
    assert cfg.lr == pytest.approx(1e-5)
    assert cfg.critic_lr == pytest.approx(0.002)
    assert cfg.noise_lr == pytest.approx(1e-4)
    assert cfg.sigma_min == pytest.approx(0.01)
    assert cfg.sigma_max == pytest.approx(0.5)
    assert cfg.init_sigma == pytest.approx(0.1)
    assert cfg.noise_hidden_dim == 128
    assert cfg.num_flow_steps == 8
    assert cfg.stochastic_init is False


def test_reinflow_config_rejects_unknown_keys() -> None:
    """StrictModel rejects unexpected configuration keys."""
    with pytest.raises(ValidationError):
        ReinFlowConfig(unknown_extra_field=123)


@pytest.mark.parametrize(
    ("sigma_min", "init_sigma", "sigma_max"),
    [
        (0.5, 0.5, 0.5),
        (0.6, 0.55, 0.5),
        (0.1, 0.05, 0.5),
        (0.1, 0.6, 0.5),
    ],
)
def test_reinflow_config_invalid_sigma_bounds(
    sigma_min: float, init_sigma: float, sigma_max: float
) -> None:
    """Validator rejects sigma_min >= sigma_max or init_sigma outside [sigma_min, sigma_max]."""
    with pytest.raises(ValidationError):
        ReinFlowConfig(
            sigma_min=sigma_min,
            init_sigma=init_sigma,
            sigma_max=sigma_max,
        )


def test_reinflow_config_boundary_init_sigma_allowed() -> None:
    """init_sigma equal to sigma_min or sigma_max is valid when sigma_min < sigma_max."""
    cfg_low = ReinFlowConfig(sigma_min=0.05, init_sigma=0.05, sigma_max=0.5)
    cfg_high = ReinFlowConfig(sigma_min=0.05, init_sigma=0.5, sigma_max=0.5)

    assert cfg_low.init_sigma == pytest.approx(0.05)
    assert cfg_high.init_sigma == pytest.approx(0.5)


def test_reinflow_config_loads_roboeval_yaml() -> None:
    """configs/roboeval/reinflow.yaml parses cleanly into ReinFlowConfig."""
    assert _CONFIG_PATH.is_file()
    raw = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    assert "reinflow" in raw

    cfg = ReinFlowConfig(**raw["reinflow"])
    assert cfg.num_flow_steps == 8
    assert cfg.sigma_min < cfg.sigma_max
    assert cfg.sigma_min <= cfg.init_sigma <= cfg.sigma_max
    assert "mean_sigma" in cfg.console_metrics
    assert "mean_sigma" in cfg.tensorboard_metrics
