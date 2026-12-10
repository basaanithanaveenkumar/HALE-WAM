"""Observations scaled to zero mean and unit variance, per value."""

from __future__ import annotations

import numpy as np

from Halo_VLA.rl.mujoco.normalization.running_mean_std import RunningMeanStd


class ObservationNormalizer:
    """Args:
    size: values per observation.
    clip: normalised values are cut to ``[-clip, clip]``.
    enabled: when ``False`` observations only become ``float32``.
    """

    def __init__(self, size: int, clip: float = 10.0, enabled: bool = True) -> None:
        self.stats, self.clip, self.enabled = RunningMeanStd((size,)), clip, enabled

    def __call__(self, observations: np.ndarray, update: bool = False) -> np.ndarray:
        """``observations [B, size]``; ``update`` adds them to the statistics first (training)."""
        observations = np.asarray(observations, np.float64)
        if not self.enabled:
            return observations.astype(np.float32)
        if update:
            self.stats.update(observations)
        scaled = (observations - self.stats.mean) / np.sqrt(self.stats.var + 1e-8)
        return np.clip(scaled, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return self.stats.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.stats.load_state_dict(state)
