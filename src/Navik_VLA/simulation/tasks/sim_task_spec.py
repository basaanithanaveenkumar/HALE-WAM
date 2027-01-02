"""Immutable specification for one parameterized MuJoCo bimanual task."""

from __future__ import annotations

from dataclasses import dataclass

from Navik_VLA.simulation.config.scene_config import SceneConfig


@dataclass(frozen=True)
class SimTaskSpec:
    """One parameterized bimanual manipulation task specification."""

    task_id: str
    family: str
    instruction: str
    scene: SceneConfig
    lift_height: float
    perturbation_impulse: float = 0.0
