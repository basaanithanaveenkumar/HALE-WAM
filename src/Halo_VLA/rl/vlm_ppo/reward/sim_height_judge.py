"""Ground-truth control: the reward a perfect judge would give."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from Halo_VLA.rl.vlm_ppo.reward.reward_judge import REWARD_JUDGES, RewardJudge


class SimHeightJudge(RewardJudge):
    """Score = true bar rise divided by ``full_scale`` metres, clipped to ``[0, 1]``.

    Used to tell a failing VLM apart from a failing PPO, and by the offline smoke test.
    """

    def __init__(self, full_scale: float = 0.15) -> None:
        self.full_scale = full_scale

    def score(self, frames: Sequence[np.ndarray], lifts: Sequence[float]) -> np.ndarray:
        return np.clip(np.asarray(lifts, np.float32) / self.full_scale, 0.0, 1.0)


REWARD_JUDGES.register_module(name="sim_height")(SimHeightJudge)
