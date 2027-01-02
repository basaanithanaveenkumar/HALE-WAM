"""The scripted expert, stopped after the lift."""

from __future__ import annotations

import numpy as np

from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.bimanual.datagen.scripted_expert import ScriptedExpert


class LiftExpert(ScriptedExpert):
    """Approach, grasp and raise the bar by ``lift`` metres, then hold it there."""

    #: index of the plan's waypoint at which the lift is complete (start, approach x2, grasp, lift)
    LIFT_END = 4

    def __init__(self, env: BimanualEnv, start_offset: float, lift: float) -> None:
        self.LIFT = lift  # read by the parent while it plans
        super().__init__(env, start_offset)

    def control_at(self, t: float) -> np.ndarray:
        """Control targets ``[14]`` at ``t`` seconds; constant once the lift is done."""
        return super().control_at(min(t, self.times[self.LIFT_END]))
