"""Single synchronous step output from :class:`EnvPool`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoolStep:
    """One step of every environment. Arrays have ``num_envs`` rows.

    Args:
        observations: what each environment shows now (a new episode's first one if it ended).
        rewards: raw rewards.
        terminated: the episode reached a terminal state (no value after it).
        truncated: the episode was cut by the time limit (the state still has a value).
        final_observations: the last observation of an ended episode; equals
            ``observations`` where nothing ended.
    """

    observations: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    final_observations: np.ndarray

    @property
    def ended(self) -> np.ndarray:
        return self.terminated | self.truncated
