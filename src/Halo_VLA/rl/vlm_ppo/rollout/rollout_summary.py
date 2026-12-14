"""Averages over a set of episodes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from Halo_VLA.rl.vlm_ppo.rollout.judged_episode import JudgedEpisode


@dataclass(frozen=True)
class RolloutSummary:
    """Judge score is what PPO maximises; lift and success are the simulator's truth."""

    judge_score: float
    final_lift: float
    max_lift: float
    success_rate: float
    episodes: int

    @classmethod
    def of(cls, episodes: list[JudgedEpisode]) -> RolloutSummary:
        return cls(
            judge_score=float(np.mean([e.scores.mean() for e in episodes])),
            final_lift=float(np.mean([e.lifts[-1] for e in episodes])),
            max_lift=float(np.mean([e.lifts.max() for e in episodes])),
            success_rate=float(np.mean([e.success for e in episodes])),
            episodes=len(episodes),
        )

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def __str__(self) -> str:
        return (
            f"judge score {self.judge_score:.3f} | final lift {self.final_lift * 100:.1f} cm | "
            f"max lift {self.max_lift * 100:.1f} cm | success {self.success_rate:.0%} "
            f"({self.episodes} episodes)"
        )
