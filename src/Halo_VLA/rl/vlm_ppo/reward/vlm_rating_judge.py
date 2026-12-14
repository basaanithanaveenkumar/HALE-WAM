"""The VLM rates progress with a digit; the score is the expected digit."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from Halo_VLA.rl.vlm_ppo.reward.reward_judge import REWARD_JUDGES, RewardJudge


class VlmRatingJudge(RewardJudge):
    """Score = expected rating over the digits 0-9, divided by 9.

    Using the whole distribution, not only the likeliest digit, gives a smooth reward.

    Args:
        vlm: anything with :meth:`VlmModel.answer_probabilities`.
        question: the full question, with the task already filled in.
    """

    DIGITS = tuple("0123456789")

    def __init__(self, vlm, question: str) -> None:
        self.vlm, self.question = vlm, question

    def score(self, frames: Sequence[np.ndarray], lifts: Sequence[float]) -> np.ndarray:
        probabilities = self.vlm.answer_probabilities(frames, self.question, self.DIGITS)  # [N, 10]
        return (probabilities @ np.arange(10, dtype=np.float32) / 9.0).astype(np.float32)


REWARD_JUDGES.register_module(name="vlm_rating")(VlmRatingJudge)
