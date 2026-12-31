"""Tests for FPOConfig schema validation and YAML loading."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.fpo.fpo_config import FPOConfig

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CONFIG_PATH = _REPO_ROOT / "configs" / "roboeval" / "fpo.yaml"


def test_fpo_config_defaults() -> None:
    """Default FPOConfig values match documented hyperparameters."""
    cfg = FPOConfig()

    assert cfg.workers == 4
    assert cfg.iterations == 60
    assert cfg.episodes_per_iteration == 32
    assert cfg.epochs == 4
    assert cfg.batch_size == 512
    assert cfg.num_flow_steps == 8
    assert cfg.num_cfm_samples == 8
    assert cfg.init_noise_std == pytest.approx(1.0)
    assert cfg.ratio_temperature == pytest.approx(1.0)
    assert cfg.max_log_ratio == pytest.approx(10.0)
    assert cfg.loss_type == "mse"
    assert cfg.t_min == pytest.approx(0.02)
    assert cfg.t_max == pytest.approx(0.98)
    assert cfg.use_recorded_noise is True


def test_fpo_config_rejects_unknown_keys_and_bad_loss_type() -> None:
    """StrictModel rejects unknown keys and unsupported loss_type literals."""
    with pytest.raises(ValidationError):
        FPOConfig(unknown_extra_field=True)

    with pytest.raises(ValidationError):
        FPOConfig(loss_type="l1")  # type: ignore[arg-type]


@pytest.mark.parametrize(("t_min", "t_max"), [(0.5, 0.5), (0.8, 0.2)])
def test_fpo_config_invalid_time_range(t_min: float, t_max: float) -> None:
    """Validator rejects t_min >= t_max."""
    with pytest.raises(ValidationError):
        FPOConfig(t_min=t_min, t_max=t_max)


def test_fpo_config_loads_roboeval_yaml() -> None:
    """configs/roboeval/fpo.yaml parses cleanly into FPOConfig."""
    assert _CONFIG_PATH.is_file()
    raw = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8"))
    assert "fpo" in raw

    cfg = FPOConfig(**raw["fpo"])
    assert cfg.num_flow_steps == 8
    assert cfg.num_cfm_samples == 8
    assert cfg.t_min < cfg.t_max
    assert "ratio_mean" in cfg.console_metrics
    assert "cfm_loss_new" in cfg.tensorboard_metrics
