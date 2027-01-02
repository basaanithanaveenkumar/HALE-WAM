"""Verify every YAML config is standalone, uses single-choice blocks without unused params, and loads cleanly."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from hale_core.config import load_registered_config

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.overrides import apply_model_overrides
from Navik_VLA.core.config.run_config import load_vla_config
from Navik_VLA.rl.config import VlmPpoConfig

_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs"
_ALL_YAMLS = sorted(_CONFIG_ROOT.rglob("*.yaml"))
_VLM_PPO_YAMLS = sorted(
    p
    for p in _ALL_YAMLS
    if ("rl" in p.parts and "bimanual" not in p.name)
    or ("rl_mujoco" not in p.parts and p.name in ("ppo.yaml", "grpo.yaml"))
)
_VLA_YAMLS = sorted(
    p
    for p in _ALL_YAMLS
    if "rl" not in p.parts
    and "rl_mujoco" not in p.parts
    and "vita" not in p.parts
    and "logging" not in p.parts
    and p.name not in ("droid_compare.yaml", "ppo.yaml", "grpo.yaml")
)


@pytest.mark.parametrize("yaml_path", _ALL_YAMLS, ids=lambda p: str(p.relative_to(_CONFIG_ROOT)))
def test_yaml_is_standalone_and_organized(yaml_path: Path) -> None:
    raw = yaml.safe_load(yaml_path.read_text())
    assert isinstance(raw, dict)
    assert "inherits" not in raw, f"{yaml_path} must be self-contained without `inherits:`"
    if yaml_path.parent == _CONFIG_ROOT:
        assert yaml_path.name == "base.yaml", f"Dangling root config found: {yaml_path}"


@pytest.mark.parametrize("yaml_path", _VLA_YAMLS, ids=lambda p: str(p.relative_to(_CONFIG_ROOT)))
def test_vla_yaml_loads_and_applies_overrides(yaml_path: Path) -> None:
    run = load_vla_config(yaml_path)
    cfg = NavikVLMConfig()
    apply_model_overrides(cfg, run.model_overrides())
    expected_consistency = run.model.consistency.choice == "depth_action"
    assert cfg.depth_action_consistency_enabled is expected_consistency


@pytest.mark.parametrize("yaml_path", _VLM_PPO_YAMLS, ids=lambda p: str(p.relative_to(_CONFIG_ROOT)))
def test_vlm_ppo_yaml_loads_strictly(yaml_path: Path) -> None:
    cfg = load_registered_config(yaml_path, schema="vlm_ppo")
    assert isinstance(cfg, VlmPpoConfig)
    assert cfg.bc_warm_start is False


@pytest.mark.parametrize(
    "yaml_path",
    sorted(p for p in _ALL_YAMLS if "logging" in p.parts),
    ids=lambda p: str(p.relative_to(_CONFIG_ROOT)),
)
def test_logging_yaml_loads_strictly(yaml_path: Path) -> None:
    from Navik_VLA.logging_utils.logging_config import LoggingConfig, load_logging_config

    cfg = load_logging_config(yaml_path)
    assert isinstance(cfg, LoggingConfig)
