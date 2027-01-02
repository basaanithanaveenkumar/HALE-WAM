"""Tests for Navik_VLA.hub.navik_sync_config."""

from __future__ import annotations

from typing import Any

import pytest

from Navik_VLA.hub.navik_sync_config import (
    DEFAULT_NAVIK_REPO_ID,
    NAVIK_TAGLINE,
    NavikSyncConfig,
)


def test_navik_sync_config_defaults() -> None:
    """Verify default field values and NAVIK tagline constants."""
    cfg = NavikSyncConfig()

    assert DEFAULT_NAVIK_REPO_ID == "naveenkumarbasaanitha/NAVIK"
    assert cfg.repo_id == "naveenkumarbasaanitha/NAVIK"
    assert cfg.private is False
    assert cfg.interval_seconds == 7200.0
    assert cfg.enabled is True
    assert cfg.sync_on_exit is True
    assert "NAVIK" in NAVIK_TAGLINE
    assert "Sailor" in NAVIK_TAGLINE


def test_from_mapping_none_returns_defaults() -> None:
    """Verify from_mapping(None) returns the default configuration."""
    cfg = NavikSyncConfig.from_mapping(None)

    assert cfg == NavikSyncConfig()


def test_from_mapping_interval_hours_and_overrides() -> None:
    """Verify from_mapping converts interval_hours and applies overrides."""
    cfg = NavikSyncConfig.from_mapping(
        {
            "interval_hours": 1.5,
            "private": True,
            "repo_id": "user/repo",
            "path_in_repo_prefix": " runs/exp ",
        }
    )

    assert cfg.interval_seconds == pytest.approx(5400.0)
    assert cfg.private is True
    assert cfg.repo_id == "user/repo"
    assert cfg.path_in_repo_prefix.strip() == "runs/exp"


@pytest.mark.parametrize("bad_repo_id", ["", "   "])
def test_invalid_repo_id_raises_value_error(bad_repo_id: str) -> None:
    """Verify empty or whitespace-only repo_id raises ValueError."""
    with pytest.raises(ValueError):
        NavikSyncConfig(repo_id=bad_repo_id)

    with pytest.raises(ValueError):
        NavikSyncConfig.from_mapping({"repo_id": bad_repo_id})


@pytest.mark.parametrize("bad_interval", [0, 0.0, -1.0, -3600.0])
def test_invalid_interval_raises_value_error(bad_interval: float) -> None:
    """Verify non-positive interval_seconds and interval_hours raise ValueError."""
    with pytest.raises(ValueError):
        NavikSyncConfig(interval_seconds=bad_interval)

    with pytest.raises(ValueError):
        NavikSyncConfig.from_mapping({"interval_seconds": bad_interval})

    with pytest.raises(ValueError):
        NavikSyncConfig.from_mapping({"interval_hours": bad_interval})


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("private", "true"),
        ("private", 1),
        ("enabled", "false"),
        ("enabled", 0),
        ("sync_on_exit", "yes"),
        ("sync_on_exit", 1),
    ],
)
def test_non_bool_flags_raise_value_error(field_name: str, bad_value: Any) -> None:
    """Verify non-bool values for boolean flags raise ValueError."""
    with pytest.raises(ValueError):
        NavikSyncConfig.from_mapping({field_name: bad_value})
