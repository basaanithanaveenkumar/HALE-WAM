"""Unit tests for ``Navik_VLA.data.datasets.droid_dataset.droid_config.DROIDConfig``."""

from __future__ import annotations

from Navik_VLA.data.datasets.droid_dataset.droid_config import DROIDConfig


def test_droid_config_defaults_include_single_token_multiplicity() -> None:
    """``DROIDConfig`` defaults both token-multiplicity fields to 1."""
    cfg = DROIDConfig(data_root="")
    assert cfg.num_world_tokens_per_frame == 1
    assert cfg.num_action_query_tokens == 1


def test_droid_config_accepts_multi_token_overrides() -> None:
    """Explicit multi-token overrides are preserved on ``DROIDConfig``."""
    cfg = DROIDConfig(
        data_root="",
        num_world_tokens_per_frame=4,
        num_action_query_tokens=4,
    )
    assert cfg.num_world_tokens_per_frame == 4
    assert cfg.num_action_query_tokens == 4
