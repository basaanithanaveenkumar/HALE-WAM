"""A tiny deterministic environment for tests: the state counts steps."""

import gymnasium as gym
import numpy as np


class CountingEnv(gym.Env):
    """Observation = [step]; reward 1 per step; terminates at ``terminal_at`` (if set);
    the time limit is handled by the caller."""

    def __init__(self, terminal_at: int | None = None, limit: int = 1000) -> None:
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1,), np.float64)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.terminal_at, self.limit = terminal_at, limit

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return np.array([0.0]), {}

    def step(self, action):
        self.t += 1
        terminated = self.terminal_at is not None and self.t >= self.terminal_at
        truncated = not terminated and self.t >= self.limit
        return np.array([float(self.t)]), 1.0, terminated, truncated, {"is_success": terminated}
