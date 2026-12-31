"""Tests for PiRLConfig defaults, validation, and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.pi_rl.pi_rl_config import PiRLConfig
from Halo_VLA.rl.config.vlm_ppo_config import VlmPpoConfig

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_pi_rl_config_defaults() -> None:
    """Default PiRLConfig values are valid and self-consistent."""
    cfg = PiRLConfig()
    assert cfg.mode == "flow_sde"
    assert cfg.num_flow_steps == 8
    assert cfg.eval_steps == 12
    assert cfg.schedule == "flow_grpo"
    assert 0.0 < cfg.sigma_min < cfg.sigma_max
    assert cfg.sigma_min <= cfg.init_sigma <= cfg.sigma_max
    assert "success_rate" in cfg.console_metrics
    assert "mean_sigma" in cfg.tensorboard_metrics


@pytest.mark.parametrize("mode", ["flow_noise", "flow_sde"])
def test_pi_rl_config_valid_modes(mode: str) -> None:
    """Both Flow-Noise and Flow-SDE modes are accepted."""
    cfg = PiRLConfig(mode=mode)  # type: ignore[arg-type]
    assert cfg.mode == mode


def test_pi_rl_config_invalid_mode() -> None:
    """Unsupported mode names raise ValidationError."""
    with pytest.raises(ValidationError):
        PiRLConfig(mode="flow_ode")  # type: ignore[arg-type]


@pytest.mark.parametrize("schedule", ["flow_grpo", "cosine", "constant"])
def test_pi_rl_config_valid_schedules(schedule: str) -> None:
    """All documented noise schedules are accepted."""
    cfg = PiRLConfig(schedule=schedule)  # type: ignore[arg-type]
    assert cfg.schedule == schedule


def test_pi_rl_config_bounds_and_strict_validation() -> None:
    """Out-of-range hyperparameters, invalid sigma bounds, and unknown fields fail."""
    with pytest.raises(ValidationError):
        PiRLConfig(unknown_field=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        PiRLConfig(num_flow_steps=0)

    with pytest.raises(ValidationError):
        PiRLConfig(gamma=1.5)

    with pytest.raises(ValidationError):
        PiRLConfig(sigma_min=0.5, sigma_max=0.5, init_sigma=0.5)

    with pytest.raises(ValidationError):
        PiRLConfig(sigma_min=0.2, sigma_max=0.5, init_sigma=0.1)

    with pytest.raises(ValidationError):
        PiRLConfig(sigma_min=0.1, sigma_max=0.3, init_sigma=0.4)


def test_pi_rl_yaml_loads_and_validates() -> None:
    """configs/roboeval/pi_rl.yaml validates as both PiRLConfig and VlmPpoConfig."""
    yaml_path = REPO_ROOT / "configs" / "roboeval" / "pi_rl.yaml"
    raw = yaml.safe_load(yaml_path.read_text())

    section_cfg = PiRLConfig.model_validate(raw["pi_rl"])
    assert section_cfg.mode == "flow_sde"
    assert section_cfg.num_flow_steps == 8
    assert section_cfg.eval_steps == 12

    full_cfg = VlmPpoConfig.model_validate(raw)
    assert full_cfg.algorithm == "pi_rl"
    assert full_cfg.bc_warm_start is False
