"""Rewards divided by the spread of the discounted return, as in the PPO paper's code."""

from __future__ import annotations

import numpy as np

from Halo_VLA.rl.mujoco.normalization.running_mean_std import RunningMeanStd


class RewardScaler:
    """Keeps rewards of any task near unit scale without shifting them (a shift would change
    which behaviour is optimal when episodes can end early).

    Args:
        num_envs: parallel environments; each has its own running return.
        gamma: discount of the algorithm.
        clip: scaled rewards are cut to ``[-clip, clip]``.
        enabled: when ``False`` rewards pass through unchanged.
    """

    def __init__(self, num_envs: int, gamma: float, clip: float = 10.0, enabled: bool = True):
        self.stats, self.gamma, self.clip, self.enabled = RunningMeanStd(), gamma, clip, enabled
        self._returns = np.zeros(num_envs)

    def __call__(self, rewards: np.ndarray, episode_ends: np.ndarray) -> np.ndarray:
        """Scale one step's ``rewards [num_envs]``; ``episode_ends`` restarts those returns."""
        if not self.enabled:
            return np.asarray(rewards, np.float32)
        self._returns = self._returns * self.gamma + rewards
        self.stats.update(self._returns)
        self._returns[episode_ends] = 0.0
        scaled = rewards / np.sqrt(self.stats.var + 1e-8)
        return np.clip(scaled, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return self.stats.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.stats.load_state_dict(state)
