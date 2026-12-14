"""Verify every VLA YAML config loads and passes apply_model_overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.config.overrides import apply_model_overrides
from Halo_VLA.config.run_config import load_vla_config

_CONFIG_ROOT = Path(__file__).resolve().parents[4] / "configs"
_VLA_YAMLS = sorted(
    p
    for p in _CONFIG_ROOT.rglob("*.yaml")
    if "rl" not in p.parts
    and "rl_mujoco" not in p.parts
    and "vita" not in p.parts
    and p.name != "droid_compare.yaml"
)


@pytest.mark.parametrize("yaml_path", _VLA_YAMLS, ids=lambda p: str(p.relative_to(_CONFIG_ROOT)))
def test_vla_yaml_loads_and_applies_overrides(yaml_path: Path) -> None:
    run = load_vla_config(yaml_path)
    cfg = HaloVLMConfig()
    apply_model_overrides(cfg, run.model_overrides())
    assert run.model.world_model.consistency.enabled is True
    assert cfg.depth_action_consistency_enabled is True
