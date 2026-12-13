"""Weights of the shaped reward of the ALOHA and G1 tasks."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class RewardConfig(StrictModel):
    """Every step: ``- reach * d_hands - goal * d_goal + lift * h - control * |a|^2``, plus
    ``success`` once the task's own success test holds.

    ``d_hands`` is the mean distance from each hand to its grasp point on the object, ``d_goal``
    the distance from the object to its goal and ``h`` the object's height above its start,
    capped at ``lift_cap``. Distances and heights are in metres.
    """

    reach: float = Field(1.0, ge=0)
    goal: float = Field(2.0, ge=0)
    lift: float = Field(5.0, ge=0)
    lift_cap: float = Field(0.1, gt=0)
    success: float = Field(10.0, ge=0)
    control: float = Field(0.01, ge=0)
