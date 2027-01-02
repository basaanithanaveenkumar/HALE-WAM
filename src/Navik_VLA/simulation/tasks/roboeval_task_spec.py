"""Metadata dataclass for one RoboEval bimanual manipulation task family."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoboEvalTaskSpec:
    """Metadata for one RoboEval bimanual task family."""

    task_family: str
    object_name: str
    default_instruction: str
    success_height: float = 0.08
    max_steps: int = 150
