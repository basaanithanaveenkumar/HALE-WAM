"""Before trusting a judge: does its score follow the true bar height?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from Halo_VLA.rl.vlm_ppo.reward.reward_judge import RewardJudge
from Halo_VLA.rl.vlm_ppo.task.lift_expert import LiftExpert
from Halo_VLA.rl.vlm_ppo.task.lift_task import LiftTask


@dataclass(frozen=True)
class FidelityResult:
    """Rank correlation and ranking accuracy of the judge against the simulator."""

    spearman: float
    auc: float
    lifts: np.ndarray
    scores: np.ndarray

    def __str__(self) -> str:
        return (
            f"Spearman {self.spearman:.3f} | AUC (bar up by 5 cm or not) {self.auc:.3f} | "
            f"score range {self.scores.min():.3f}-{self.scores.max():.3f} | {len(self.scores)} frames"
        )


class JudgeFidelity:
    """Has the scripted expert lift the bar and scores what the camera saw."""

    #: the expert lifts this high, well above anything the policy is cloned from (m)
    LIFT = 0.15
    #: a frame counts as "lifted" for the AUC above this rise (m)
    LIFTED = 0.05

    def __init__(self, task: LiftTask, judge: RewardJudge) -> None:
        self.task, self.judge = task, judge

    def measure(self, seeds: tuple[int, ...] = (20_000, 20_001), every: int = 5) -> FidelityResult:
        env, renderer = self.task.env, self.task.new_renderer()
        frames, lifts = [], []
        for seed in seeds:
            self.task.reset(seed)
            expert = LiftExpert(env, env.start_offset, self.LIFT)
            for step in range(self.task.config.max_steps):
                target = expert.control_at((step + 1) * env.config.policy_dt)
                self.task.step((target - env.data.ctrl) / env.action_scale)
                if (step + 1) % every == 0:
                    frames.append(self.task.render(renderer))
                    lifts.append(self.task.lift())
        renderer.close()
        scores = self.judge.score(frames, lifts)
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
