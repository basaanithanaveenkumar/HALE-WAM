"""The interface every reward source implements, and its registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from hale_core.registry import NamedRegistry

#: config name -> :class:`RewardJudge` subclass
REWARD_JUDGES = NamedRegistry("reward judge")


class RewardJudge(ABC):
    """Scores how far a task has progressed, one number in ``[0, 1]`` per moment."""

    @abstractmethod
    def score(self, frames: Sequence[np.ndarray], lifts: Sequence[float]) -> np.ndarray:
        """``N`` camera frames ``[H, W, 3]`` -> ``[N]`` scores.

        Args:
            frames: what the camera saw.
            lifts: the simulator's true bar rise (m) at those moments. Only the ground-truth
                control judge may read it; a vision judge must ignore it.
        """
