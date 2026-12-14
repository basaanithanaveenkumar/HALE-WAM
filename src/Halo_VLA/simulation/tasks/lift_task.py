"""The bar-lifting task: the bimanual scene, a camera and the ground-truth height."""

from __future__ import annotations

import mujoco
import numpy as np

from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.config.env_config import EnvConfig
from Halo_VLA.simulation.config.scene_config import SceneConfig
from Halo_VLA.simulation.config.task_config import TaskConfig


class LiftTask:
    """One episode of lifting the bar with both arms.

    There is no built-in reward: a :class:`RewardJudge` provides it. ``lift()`` is the
    simulator's ground truth, used only to check the judge and the policy.

    State ``[27]``: 12 arm joints, 14 control targets, fraction of the episode elapsed. The
    bar's position is deliberately left out, so the policy has to see it.
    """

    STATE_DIM = 12 + 14 + 1
    ACT_DIM = BimanualEnv.ACT_DIM

    def __init__(self, scene: SceneConfig, env: EnvConfig, task: TaskConfig) -> None:
        self.config = task
        self.env = BimanualEnv(scene, env.model_copy(update={"max_steps": task.max_steps}))
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = task.camera_lookat
        self.camera.distance = task.camera_distance
        self.camera.azimuth = task.camera_azimuth
        self.camera.elevation = task.camera_elevation
        self._start_height = 0.0

    @property
    def height(self) -> float:
        """Height of the bar's centre above the floor (m)."""
        return float(self.env.data.qpos[self.env.bar_qadr + 2])

    def lift(self) -> float:
        """How far the bar has risen since the start of the episode (m)."""
        return self.height - self._start_height

    def reset(self, seed: int) -> None:
        """Start the episode that ``seed`` describes."""
        self.env.reset(np.random.default_rng(seed))
        self._start_height = self.height

    def state(self) -> np.ndarray:
        """The policy's proprioceptive input ``[27]``."""
        data = self.env.data
        elapsed = self.env.t / self.config.max_steps
        return np.concatenate([data.qpos[self.env.arm_qadr], data.ctrl, [elapsed]]).astype(np.float32)

    def step(self, action: np.ndarray) -> None:
        """Change the control targets by ``action [14]`` in ``[-1, 1]``."""
        self.env.step(action)

    def render(self, renderer: mujoco.Renderer) -> np.ndarray:
        """The judge's and policy's view ``[H, W, 3]`` uint8."""
        renderer.update_scene(self.env.data, self.camera)
        return renderer.render().copy()

    def new_renderer(self) -> mujoco.Renderer:
        """A renderer of the configured size; works for any task built from the same scene."""
        size = self.config.image_size
        return mujoco.Renderer(self.env.model, size, size)
