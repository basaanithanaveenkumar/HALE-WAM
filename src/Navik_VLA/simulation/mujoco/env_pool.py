"""Several environments stepped in lock-step, restarting each one as its episode ends."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from Navik_VLA.simulation.mujoco.pool_step import PoolStep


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
