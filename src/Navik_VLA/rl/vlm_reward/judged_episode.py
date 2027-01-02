"""One episode, with what the judge and the simulator said about it."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from Navik_VLA.rl.rollout.episode import Episode


@dataclass
class JudgedEpisode(Episode):
    """An :class:`Episode` whose reward came from a judge.

    Attributes:
        lifts: ``[T]`` true bar rise after each step (m). Never used as reward by a VLM run.
        scores: ``[K]`` judge scores.
        score_steps: ``[K]`` the step each score was taken after.
        frames: ``[K, H, W, 3]`` the judged frames.
        success_height: the rise that counts as success (m).
    """

    lifts: np.ndarray = field(default_factory=lambda: np.zeros(0))
    scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    score_steps: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    frames: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 3), np.uint8))
    success_height: float = 0.0
    positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.float64))

    @property
    def success(self) -> bool:
        """Whether the bar ended the episode high enough, by the simulator's measure."""
        return bool(len(self.lifts) and self.lifts[-1] >= self.success_height)
