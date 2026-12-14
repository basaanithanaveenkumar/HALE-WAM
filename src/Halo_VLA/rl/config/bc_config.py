"""Behaviour-cloning settings."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class BCConfig(StrictModel):
    """Supervised training of the actor, and the critic's warm start."""

    epochs: int = Field(100, gt=0)
    batch_size: int = Field(256, gt=0)
    lr: float = Field(1e-3, gt=0)
    gamma: float = Field(0.99, gt=0, le=1)
    seed: int = 0
    checkpoint: str = "outputs/bimanual/bc.pt"
