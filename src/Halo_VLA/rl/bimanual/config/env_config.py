"""Timing, randomisation and action scaling of the environment."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class EnvConfig(StrictModel):
    """Settings of one episode. An action is a change of the control target per policy step."""

    policy_dt: float = Field(0.1, gt=0)
    max_steps: int = Field(150, gt=0)
    start_offset: float = Field(0.015, ge=0)
    settle_steps: int = Field(100, ge=0)
    #: largest joint change per step (radians) and gripper change per step (metres)
    joint_step: float = Field(0.15, gt=0)
    gripper_step: float = Field(0.012, gt=0)
