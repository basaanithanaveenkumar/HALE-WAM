"""Makes environments of one backend."""

from __future__ import annotations

from abc import ABC, abstractmethod

import gymnasium as gym

from Navik_VLA.simulation.config.mujoco_env_config import EnvConfig


class EnvBuilder(ABC):
    """Every environment it builds has a ``Box`` observation and actions in ``[-1, 1]``.

    Args:
        config: the run's ``env`` section.
    """

    def __init__(self, config: EnvConfig) -> None:
        self.config = config

    @abstractmethod
    def build(self) -> gym.Env:
        """A new environment with a time limit; call ``reset`` before stepping it."""
