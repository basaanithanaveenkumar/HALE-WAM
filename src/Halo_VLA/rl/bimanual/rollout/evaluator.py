"""Scores a policy with deterministic actions on fixed seeds."""

from __future__ import annotations

import numpy as np
import torch

from Halo_VLA.rl.bimanual.config.eval_config import EvalConfig
from Halo_VLA.rl.bimanual.rollout.eval_result import EvalResult
from Halo_VLA.rl.bimanual.rollout.rollout_pool import RolloutPool


class Evaluator:
    """Every policy sees the same episodes, so two results can be compared."""

    def __init__(self, pool: RolloutPool, config: EvalConfig) -> None:
        self.pool = pool
        self.config = config

    def evaluate(self, actor: torch.nn.Module) -> EvalResult:
        """Run ``config.episodes`` episodes with the mean action."""
        first = self.config.first_seed
        episodes = self.pool.collect(actor, list(range(first, first + self.config.episodes)), explore=False)
        steps = [len(e.reward) for e in episodes if e.success]
        return EvalResult(
            success_rate=float(np.mean([e.success for e in episodes])),
            steps_to_success=float(np.mean(steps)) if steps else float("nan"),
            episodes=len(episodes),
        )
