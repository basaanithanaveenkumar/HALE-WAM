"""Tests for FlowGRPOConfig defaults, validation, and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_config import FlowGRPOConfig
from Halo_VLA.rl.config.vlm_ppo_config import VlmPpoConfig

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_flow_grpo_config_defaults() -> None:
    """Default FlowGRPOConfig values are valid and self-consistent."""
    cfg = FlowGRPOConfig()
    assert cfg.group_size == 4
    assert cfg.train_steps == 4
    assert cfg.eval_steps == 12
    assert cfg.schedule == "flow_grpo"
    assert cfg.noise_level > 0.0
    assert cfg.min_log_std < cfg.max_log_std
    assert "ref_kl" in cfg.console_metrics
    assert "mean_chain_norm" in cfg.tensorboard_metrics


def test_flow_grpo_config_strict_validation() -> None:
    """Unknown fields and out-of-range hyperparameters are rejected."""
    with pytest.raises(ValidationError):
        FlowGRPOConfig(unknown_field=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        FlowGRPOConfig(group_size=2)

    with pytest.raises(ValidationError):
        FlowGRPOConfig(train_steps=0)

    with pytest.raises(ValidationError):
        FlowGRPOConfig(train_timestep_fraction=1.5)

    with pytest.raises(ValidationError):
        FlowGRPOConfig(min_log_std=0.0, max_log_std=-1.0)


@pytest.mark.parametrize("schedule", ["flow_grpo", "cosine", "constant"])
def test_flow_grpo_config_valid_schedules(schedule: str) -> None:
    """All documented diffusion schedules are accepted."""
    cfg = FlowGRPOConfig(schedule=schedule)  # type: ignore[arg-type]
    assert cfg.schedule == schedule


def test_flow_grpo_config_invalid_schedule() -> None:
    """Unsupported schedule names raise ValidationError."""
    with pytest.raises(ValidationError):
        FlowGRPOConfig(schedule="linear")  # type: ignore[arg-type]


def test_flow_grpo_yaml_loads_and_validates() -> None:
    """configs/roboeval/flow_grpo.yaml validates as both FlowGRPOConfig and VlmPpoConfig."""
    yaml_path = REPO_ROOT / "configs" / "roboeval" / "flow_grpo.yaml"
    raw = yaml.safe_load(yaml_path.read_text())

    section_cfg = FlowGRPOConfig.model_validate(raw["flow_grpo"])
    assert section_cfg.schedule == "flow_grpo"
    assert section_cfg.train_steps == 4
    assert section_cfg.eval_steps == 12

    full_cfg = VlmPpoConfig.model_validate(raw)
    assert full_cfg.algorithm == "flow_grpo"
    assert full_cfg.bc_warm_start is False
