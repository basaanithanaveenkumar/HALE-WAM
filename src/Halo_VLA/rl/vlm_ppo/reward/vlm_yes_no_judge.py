"""The VLM answers yes or no; the score is how likely "Yes" is."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from Halo_VLA.rl.vlm_ppo.reward.reward_judge import REWARD_JUDGES, RewardJudge


class VlmYesNoJudge(RewardJudge):
    """Score = P("yes") against P("no").

    Args:
        vlm: anything with :meth:`VlmModel.answer_probabilities`.
        question: a yes/no question, with the task already filled in.
    """

    def __init__(self, vlm, question: str) -> None:
        self.vlm, self.question = vlm, question

    def score(self, frames: Sequence[np.ndarray], lifts: Sequence[float]) -> np.ndarray:
        # Lowercase is the form the model answers in.
        probabilities = self.vlm.answer_probabilities(frames, self.question, ("yes", "no"))  # [N, 2]
        return probabilities[:, 0].astype(np.float32)


REWARD_JUDGES.register_module(name="vlm_yes_no")(VlmYesNoJudge)
