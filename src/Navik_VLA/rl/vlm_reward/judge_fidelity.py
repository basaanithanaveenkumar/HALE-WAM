"""Before trusting a judge: does its score follow the true bar height?"""

from __future__ import annotations

import numpy as np

from Navik_VLA.rl.vlm_reward.fidelity_result import FidelityResult
from Navik_VLA.rl.vlm_reward.reward_judge import RewardJudge
from Navik_VLA.simulation.tasks.manipulation_task import ManipulationTask


class JudgeFidelity:
    """Has the scripted expert execute the task and scores what the camera saw."""

    #: expert target level passed to ``prepare_expert`` during fidelity probing
    LIFT = 0.15
    #: a frame counts as positive for the AUC above this progress threshold
    LIFTED = 0.05

    def __init__(self, task: ManipulationTask, judge: RewardJudge) -> None:
        self.task, self.judge = task, judge

    def measure(self, seeds: tuple[int, ...] = (20_000, 20_001), every: int = 5) -> FidelityResult:
        renderer = self.task.new_renderer()
        frames, lifts, start_frames = [], [], []
        for seed in seeds:
            self.task.reset(seed)
            start_frame = self.task.render(renderer)
            self.task.prepare_expert(self.LIFT)
            for step in range(self.task.max_steps):
                self.task.step(self.task.expert_action(step))
                if (step + 1) % every == 0:
                    frames.append(self.task.render(renderer))
                    lifts.append(self.task.progress())
                    start_frames.append(start_frame)
        renderer.close()
        has_ref = hasattr(self.judge, "set_reference_frames")
        if has_ref:
            self.judge.set_reference_frames(start_frames)
        try:
            scores = self.judge.score(frames, lifts)
        finally:
            if has_ref:
                self.judge.set_reference_frames(None)
        lifts = np.array(lifts)
        return FidelityResult(
            self._spearman(scores, lifts), self._auc(scores, lifts > self.LIFTED), lifts, scores
        )

    @staticmethod
    def _ranks(values: np.ndarray) -> np.ndarray:
        """Ranks, with tied values sharing their average rank."""
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - counts + (counts - 1) / 2)[inverse]

    @classmethod
    def _spearman(cls, a: np.ndarray, b: np.ndarray) -> float:
        ra, rb = cls._ranks(a), cls._ranks(b)
        if ra.std() == 0 or rb.std() == 0:
            return float("nan")
        return float(np.corrcoef(ra, rb)[0, 1])

    @staticmethod
    def _auc(scores: np.ndarray, positive: np.ndarray) -> float:
        """Chance that a lifted frame outscores a resting one (0.5 = coin flip)."""
        high, low = scores[positive], scores[~positive]
        if len(high) == 0 or len(low) == 0:
            return float("nan")
        wins = (high[:, None] > low[None, :]).sum() + 0.5 * (high[:, None] == low[None, :]).sum()
        return float(wins / (len(high) * len(low)))
