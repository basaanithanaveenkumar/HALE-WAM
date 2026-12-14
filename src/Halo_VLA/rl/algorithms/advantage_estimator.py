"""Generalised advantage estimation."""

from __future__ import annotations

import numpy as np


class AdvantageEstimator:
    """GAE(lambda) for one episode."""

    def __init__(self, gamma: float, lam: float) -> None:
        self.gamma = gamma
        self.lam = lam

    def estimate(self, reward: np.ndarray, value: np.ndarray, terminated: bool) -> tuple[np.ndarray, np.ndarray]:
        """``reward [T]``, ``value [T+1]`` -> advantages ``[T]`` and value targets ``[T]``.

        A terminated episode has no future value. One that only ran out of time keeps the
        critic's estimate for its last observation.
        """
        value = value.copy()
        if terminated:
            value[-1] = 0.0
        advantage = np.zeros(len(reward), dtype=np.float32)
        running = 0.0
        for t in reversed(range(len(reward))):
            delta = reward[t] + self.gamma * value[t + 1] - value[t]
            running = delta + self.gamma * self.lam * running
            advantage[t] = running
        return advantage, (advantage + value[:-1]).astype(np.float32)
