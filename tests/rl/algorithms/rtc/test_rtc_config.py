"""Tests for RTCConfig defaults, prefix bounds, and mode enum validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from Halo_VLA.rl.algorithms.rtc.rtc_config import RTCConfig


def test_rtc_config_defaults() -> None:
    """Default RTCConfig values are valid and satisfy prefix bounds."""
    cfg = RTCConfig()
    assert cfg.chunk_size == 16
    assert cfg.min_prefix_steps == 0
    assert cfg.max_prefix_steps == 6
    assert 0 <= cfg.min_prefix_steps <= cfg.max_prefix_steps < cfg.chunk_size
    assert cfg.mode == "training_time"
    assert cfg.num_flow_steps == 8


@pytest.mark.parametrize("mode", ["training_time", "inference_inpaint"])
def test_rtc_config_valid_modes(mode: str) -> None:
    """Both training_time and inference_inpaint modes are accepted."""
    cfg = RTCConfig(mode=mode)  # type: ignore[arg-type]
    assert cfg.mode == mode


def test_rtc_config_invalid_mode_and_unknown_field() -> None:
    """Unsupported mode or extra fields raise ValidationError."""
    with pytest.raises(ValidationError):
        RTCConfig(mode="unknown_mode")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        RTCConfig(extra_param=1)  # type: ignore[call-arg]


def test_rtc_config_prefix_bounds() -> None:
    """Enforces 0 <= min_prefix_steps <= max_prefix_steps < chunk_size."""
    cfg_edge = RTCConfig(chunk_size=8, min_prefix_steps=7, max_prefix_steps=7)
    assert cfg_edge.max_prefix_steps == 7

    with pytest.raises(ValidationError):
        RTCConfig(chunk_size=8, min_prefix_steps=5, max_prefix_steps=4)

    with pytest.raises(ValidationError):
        RTCConfig(chunk_size=8, min_prefix_steps=0, max_prefix_steps=8)

    with pytest.raises(ValidationError):
        RTCConfig(chunk_size=8, min_prefix_steps=-1, max_prefix_steps=4)

    with pytest.raises(ValidationError):
        RTCConfig(chunk_size=0, min_prefix_steps=0, max_prefix_steps=0)
