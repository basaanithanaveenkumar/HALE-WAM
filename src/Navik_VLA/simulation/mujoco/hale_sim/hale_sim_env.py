"""A task scene as a Gymnasium environment with a shaped reward."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from Navik_VLA.simulation.config.hale_sim_config import HaleSimConfig
from Navik_VLA.simulation.mujoco.hale_sim.task_scene import TaskScene


class HaleSimEnv(gym.Env):
    """Actions in ``[-1, 1]``: joints move their target by up to ``action_scale`` rad per step;
    grippers are set directly (-1 closed, 1 open). ``info["is_success"]`` reports the task's
    own success test; the reward terms are in ``info`` too.
    """

    metadata = {"render_modes": []}

    def __init__(self, scene: TaskScene, config: HaleSimConfig) -> None:
        self.scene, self.config = scene, config
        self._low, self._high = scene.model.actuator_ctrlrange.T.copy()
        self._grippers = scene.gripper_actuators
        self.action_space = gym.spaces.Box(-1.0, 1.0, (scene.model.nu,), np.float32)
        scene.reset(np.random.default_rng(0))  # once, to learn the observation size
        size = scene.observation().shape
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, size, np.float64)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.scene.reset(self.np_random)
        self._controls = self.scene.data.ctrl.copy()
        return self.scene.observation(), {}

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        # 1. Joints move their target a little; grippers jump to the commanded opening.
        controls = self._controls + self.config.action_scale * action
        span = self._high[self._grippers] - self._low[self._grippers]
        controls[self._grippers] = (
            self._low[self._grippers] + (action[self._grippers] + 1) / 2 * span
        )
        self._controls = np.clip(controls, self._low, self._high)
        self.scene.step(self._controls)

        # 2. Shaped reward from distances, height and the success test.
        weights = self.config.reward
        position = self.scene.object_pose()[0]
        reach = float(np.linalg.norm(self.scene.grasp_points() - self.scene.hands(), axis=1).mean())
        goal = float(np.linalg.norm(position - self.scene.goal()))
        lift = float(np.clip(position[2] - self.scene.start_height(), 0.0, weights.lift_cap))
        success = self.scene.success()
        reward = (
            -weights.reach * reach
            - weights.goal * goal
            + weights.lift * lift
            + weights.success * success
            - weights.control * float(np.square(action).sum())
        )
        terminated = success and self.config.terminate_on_success
        info = {"is_success": success, "reach": reach, "goal": goal, "lift": lift}
        return self.scene.observation(), reward, terminated, False, info
