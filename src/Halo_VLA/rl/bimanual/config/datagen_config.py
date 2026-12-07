"""Demonstration generation settings."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class DatagenConfig(StrictModel):
    """How many successful demos to keep, and how much noise to execute them with."""

    episodes: int = Field(300, gt=0)
    noise: float = Field(0.3, ge=0)
    seed: int = 0
    #: give up after this many tries per wanted demo, instead of looping forever
    max_attempts_per_demo: int = Field(5, gt=0)
    path: str = "outputs/bimanual/demos.npz"
