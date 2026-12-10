"""Several environments stepped in lock-step, restarting each one as its episode ends."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym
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


class EnvPool:
    """Synchronous: simple, and fast enough for MuJoCo state observations.

    Args:
        envs: built environments.
        seed: environment ``i`` is first reset with ``seed + i``; later resets continue its RNG.
    """

    def __init__(self, envs: list[gym.Env], seed: int) -> None:
        self.envs, self.seed = envs, seed
        self._returns = np.zeros(len(envs))
        self._lengths = np.zeros(len(envs), np.int64)
        self._finished: list[dict] = []

    @property
    def observation_size(self) -> int:
        return int(np.prod(self.envs[0].observation_space.shape))

    @property
    def action_size(self) -> int:
        return int(np.prod(self.envs[0].action_space.shape))

    def reset(self) -> np.ndarray:
        """First observations ``[num_envs, obs]``."""
        return np.stack(
            [env.reset(seed=self.seed + i)[0] for i, env in enumerate(self.envs)]
        ).astype(np.float64)

    def step(self, actions: np.ndarray) -> PoolStep:
        """Apply ``actions [num_envs, act]``; ended episodes are restarted at once."""
        rows = [env.step(action) for env, action in zip(self.envs, actions, strict=True)]
        observations = np.stack([row[0] for row in rows]).astype(np.float64)
        rewards = np.array([row[1] for row in rows], np.float64)
        terminated = np.array([row[2] for row in rows], bool)
        truncated = np.array([row[3] for row in rows], bool)
        final = observations.copy()
        self._returns += rewards
        self._lengths += 1
        for i in np.flatnonzero(terminated | truncated):
            self._finished.append(
                {
                    "return": float(self._returns[i]),
                    "length": int(self._lengths[i]),
                    "success": bool(rows[i][4].get("is_success", False)),
                }
            )
            self._returns[i], self._lengths[i] = 0.0, 0
            observations[i] = self.envs[i].reset()[0]
        return PoolStep(observations, rewards, terminated, truncated, final)

    def pop_finished(self) -> list[dict]:
        """``return``, ``length`` and ``success`` of the episodes ended since the last call."""
        finished, self._finished = self._finished, []
        return finished

    def close(self) -> None:
        for env in self.envs:
            env.close()
