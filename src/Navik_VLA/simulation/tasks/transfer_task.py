"""The bimanual bar-transfer task: grasp, lift, carry to the goal stand and release."""

from __future__ import annotations

import numpy as np

from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert
from Navik_VLA.simulation.tasks.lift_task import LiftTask
from Navik_VLA.simulation.tasks.manipulation_task import MANIPULATION_TASKS


@MANIPULATION_TASKS.register_module(name="transfer")
class TransferTask(LiftTask):
    """Carry the orange bar from the start stand across to the goal stand.

    ``progress()`` reports bounded transfer progress in metres equivalent so any
    task-agnostic trainer, rollout pool, and ground-truth judge reward pickup,
    horizontal carry, and goal-stand placement while scoring drops as ``0.0``.
    """

    def make_expert(self, demo_lift: float = 0.09) -> ScriptedExpert:
        """Full 7-waypoint scripted carry-and-release controller."""
        del demo_lift
        return ScriptedExpert(self.env, self.env.start_offset)

    def progress(self) -> float:
        """Combined pickup + horizontal carry progress toward ``goal_y`` (m)."""
        x, y, z = self.env.data.qpos[self.env.bar_qadr : self.env.bar_qadr + 3]
        if float(z) < self._start_height - 0.025 or abs(float(x)) > 0.06:
            return 0.0
        lift_frac = float(np.clip((float(z) - self._start_height) / 0.09, 0.0, 1.0))
        start_y = self.env.scene.start_y + self.env.start_offset
        carry_m = float(np.clip(float(y) - start_y, 0.0, self.env.scene.shift))
        return 0.02 * lift_frac + carry_m
