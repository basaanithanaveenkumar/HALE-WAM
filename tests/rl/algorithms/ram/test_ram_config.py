"""Tests for RAMConfig defaults, validation, and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.ram.ram_config import RAMConfig
from Halo_VLA.rl.config.vlm_ppo_config import VlmPpoConfig

REPO_ROOT = Path(__file__).resolve().parents[4]


def test_ram_config_defaults() -> None:
    """Default RAMConfig values are valid and self-consistent."""
    cfg = RAMConfig()
    assert cfg.num_flow_steps == 8
    assert cfg.num_time_samples == 4
    assert cfg.target_mode == "residual"
    assert cfg.t_min < cfg.t_max
    assert cfg.kl_beta > 0.0
    assert "loss" in cfg.console_metrics
    assert "ref_mse" in cfg.tensorboard_metrics


def test_ram_config_time_interval_validation() -> None:
    """t_min must be strictly less than t_max."""
    with pytest.raises(ValidationError):
        RAMConfig(t_min=0.5, t_max=0.5)

    with pytest.raises(ValidationError):
        RAMConfig(t_min=0.8, t_max=0.2)


@pytest.mark.parametrize("target_mode", ["residual", "direct"])
def test_ram_config_valid_target_modes(target_mode: str) -> None:
    """Both 'residual' and 'direct' target modes are accepted."""
    cfg = RAMConfig(target_mode=target_mode)  # type: ignore[arg-type]
    assert cfg.target_mode == target_mode


def test_ram_config_invalid_target_mode() -> None:
    """Unknown target_mode raises ValidationError."""
    with pytest.raises(ValidationError):
        RAMConfig(target_mode="unknown")  # type: ignore[arg-type]


def test_ram_yaml_loads_and_validates() -> None:
    """configs/roboeval/ram.yaml validates as both RAMConfig and VlmPpoConfig."""
    yaml_path = REPO_ROOT / "configs" / "roboeval" / "ram.yaml"
    raw = yaml.safe_load(yaml_path.read_text())

    section_cfg = RAMConfig.model_validate(raw["ram"])
    assert section_cfg.target_mode == "residual"
    assert section_cfg.num_flow_steps == 8
    assert section_cfg.t_min < section_cfg.t_max

    full_cfg = VlmPpoConfig.model_validate(raw)
    assert full_cfg.algorithm == "ram"
    assert full_cfg.bc_warm_start is False
