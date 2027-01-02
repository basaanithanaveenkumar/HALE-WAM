"""Any Gymnasium task with continuous actions, for example ``Hopper-v5`` or ``Humanoid-v5``."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import ClipAction, RescaleAction

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.simulation.mujoco.env_builder import EnvBuilder
from Navik_VLA.simulation.mujoco.registry import ENV_BACKENDS


class GymnasiumEnvBuilder(EnvBuilder):
    """``gymnasium.make(env.id)``, with actions rescaled to ``[-1, 1]`` and clipped there."""

    def build(self) -> gym.Env:
        limit = {"max_episode_steps": self.config.max_episode_steps}
        try:
            env = gym.make(
                self.config.id,
                **(limit if self.config.max_episode_steps else {}),
                **self.config.make_kwargs,
            )
        except gym.error.Error as error:
            raise NavikVLAConfigError(f"cannot make Gymnasium task {self.config.id!r}: {error}")
        if not isinstance(env.action_space, gym.spaces.Box):
            env.close()
            raise NavikVLAConfigError(
                f"{self.config.id} has {type(env.action_space).__name__} actions; "
                "the policy here is Gaussian and needs continuous (Box) actions"
            )
        space = env.action_space
        if not (np.all(space.low == -1.0) and np.all(space.high == 1.0)):
            env = RescaleAction(env, -1.0, 1.0)
        return ClipAction(env)


ENV_BACKENDS.register_module(name="gymnasium")(GymnasiumEnvBuilder)
