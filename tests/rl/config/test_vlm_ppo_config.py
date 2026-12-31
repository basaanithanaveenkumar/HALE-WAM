"""Tests for VlmPpoConfig algorithm dispatch and RoboEval YAML configs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from Halo_VLA.rl.config.vlm_ppo_config import VlmPpoConfig

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "algorithm",
    ["ppo", "grpo", "reinflow", "fpo", "flow_grpo", "ram"],
)
def test_vlm_ppo_config_accepts_all_six_algorithms(algorithm: str) -> None:
    """VlmPpoConfig accepts all six supported RL algorithms with bc_warm_start=False default."""
    cfg = VlmPpoConfig(algorithm=algorithm)  # type: ignore[arg-type]
    assert cfg.algorithm == algorithm
    assert cfg.bc_warm_start is False


def test_vlm_ppo_config_rejects_unknown_algorithm() -> None:
    """Unknown algorithm names raise ValidationError."""
    with pytest.raises(ValidationError):
        VlmPpoConfig(algorithm="unknown_algo")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("filename", "expected_algo"),
    [
        ("ppo.yaml", "ppo"),
        ("reinflow.yaml", "reinflow"),
        ("fpo.yaml", "fpo"),
        ("flow_grpo.yaml", "flow_grpo"),
        ("ram.yaml", "ram"),
    ],
)
def test_roboeval_yaml_configs_validate_with_bc_warm_start_false(
    filename: str, expected_algo: str
) -> None:
    """All RoboEval RL YAML configs validate cleanly with bc_warm_start=False."""
    yaml_path = REPO_ROOT / "configs" / "roboeval" / filename
    raw = yaml.safe_load(yaml_path.read_text())
    cfg = VlmPpoConfig.model_validate(raw)
    assert cfg.algorithm == expected_algo
    assert cfg.bc_warm_start is False
