"""Settings every algorithm has."""

from __future__ import annotations

from hale_core.config.sections.common import StrictModel
from pydantic import Field


class AlgorithmConfig(StrictModel):
    """Each algorithm subclasses this with its own hyperparameters."""

    #: key in ``ALGORITHMS``
    type: str
    #: discount factor
    gamma: float = Field(0.99, gt=0, le=1)
