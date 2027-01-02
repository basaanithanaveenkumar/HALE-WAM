"""Bimanual hurdle-transfer task: lift over a central barrier, recover from mid-carry perturbations, and place cleanly."""

from __future__ import annotations

import numpy as np

from Navik_VLA.simulation.config.env_config import EnvConfig
from Navik_VLA.simulation.config.scene_config import SceneConfig
from Navik_VLA.simulation.config.task_config import TaskConfig
from Navik_VLA.simulation.tasks.hurdle_transfer_expert import HurdleTransferExpert
from Navik_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS
from Navik_VLA.simulation.tasks.transfer_task import TransferTask


@MANIPULATION_TASKS.register_module(name="hurdle_transfer")
class HurdleTransferTask(TransferTask):
    """Carry the orange bar over a central barrier to the goal stand under mid-carry perturbation.

    Midtrain BC sees nominal demonstrations without mid-carry disturbances and solves the
    approach/grasp/initial-lift phases; RL is required to clear the barrier reliably, recover
    from the mid-carry lateral impulse, and settle cleanly on the goal stand.
    """

    DEFAULT_HURDLE_HEIGHT = 0.16

    def __init__(
        self,
        scene: SceneConfig,
        env: EnvConfig,
        task: TaskConfig,
        enable_perturbation: bool = True,
        perturbation_impulse: float = 0.12,
    ) -> None:
        if scene.hurdle_height <= 0.0:
            scene = scene.model_copy(update={"hurdle_height": self.DEFAULT_HURDLE_HEIGHT})
        super().__init__(scene, env, task)
        self.enable_perturbation = enable_perturbation
        self.perturbation_impulse = perturbation_impulse
        self._step_count = 0
        self._perturbed = False
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self._step_count = 0
        self._perturbed = False
        self._rng = np.random.default_rng(seed)
        super().reset(seed)

    def step(self, action: np.ndarray) -> bool:
        self._step_count += 1
        if (
            self.enable_perturbation
            and not self._perturbed
            and self._step_count >= max(1, int(self.max_steps * 0.45))
        ):
            self._perturbed = True
            sign = -1.0 if self._rng.random() < 0.5 else 1.0
            self.env.data.qvel[self.env.bar_vadr] += sign * self.perturbation_impulse
        return super().step(action)

    def make_expert(self, demo_lift: float = 0.14) -> HurdleTransferExpert:
        """High-clearance 7-waypoint carry-and-release controller."""
        del demo_lift
        return HurdleTransferExpert(self.env, self.env.start_offset)

    def progress(self) -> float:
        """Combined hurdle-clearance lift + horizontal carry progress toward ``goal_y`` (m)."""
        x, y, z = self.env.data.qpos[self.env.bar_qadr : self.env.bar_qadr + 3]
        if float(z) < self._start_height - 0.025 or abs(float(x)) > 0.06:
            return 0.0
        lift_frac = float(np.clip((float(z) - self._start_height) / 0.14, 0.0, 1.0))
        start_y = self.env.scene.start_y + self.env.start_offset
        carry_m = float(np.clip(float(y) - start_y, 0.0, self.env.scene.shift))
        return 0.04 * lift_frac + carry_m
