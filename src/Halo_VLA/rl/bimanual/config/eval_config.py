"""Evaluation settings."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class EvalConfig(StrictModel):
    """Deterministic episodes on seeds that training never uses."""

    episodes: int = Field(40, gt=0)
    first_seed: int = 10_000
