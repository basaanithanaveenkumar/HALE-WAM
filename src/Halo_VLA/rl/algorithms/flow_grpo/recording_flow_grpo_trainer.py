"""Flow-GRPO trainer wrapper recording episode history, diagnostics, and TensorBoard scalars."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
from loguru import logger

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.flow_grpo.flow_grpo_trainer import FlowGRPOTrainer
from Halo_VLA.rl.rollout.episode import Episode
from Halo_VLA.rl.vlm_reward.rollout_summary import RolloutSummary


class RecordingFlowGRPOTrainer(FlowGRPOTrainer):
    """:class:`FlowGRPOTrainer` plus ``history``, diagnostic accumulator, and TensorBoard logging."""

    def __init__(self, *args, writer=None, gpu_monitor=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.gpu_monitor = gpu_monitor
        self.history: list[dict[str, float]] = []
        self.diagnostics = FlowRLDiagnosticsMetric()

    @staticmethod
    def _summarize(episodes: list[Episode]) -> dict[str, float]:
        """Summarize judged VLM episodes or plain simulated episodes."""
        if episodes and hasattr(episodes[0], "scores") and hasattr(episodes[0], "lifts"):
            summary = RolloutSummary.of(episodes).as_dict()  # type: ignore[arg-type]
            return {
                **summary,
                "final_lift_cm": summary["final_lift"] * 100.0,
                "max_lift_cm": summary["max_lift"] * 100.0,
            }
        return {
            "success_rate": float(np.mean([e.success for e in episodes])),
            "episodes": float(len(episodes)),
        }

    def update(self, episodes: list[Episode]) -> tuple[float, float]:
        """Run one Flow-GRPO update and record configured console/TensorBoard metrics."""
        ctx = (
            self.gpu_monitor.phase("rl_policy_update")
            if self.gpu_monitor is not None
            else nullcontext()
        )
        with ctx:
            ref_kl, clip_fraction = super().update(episodes)
        step = len(self.history)
        summary = self._summarize(episodes)
        scalars: dict[str, float] = {
            **summary,
            "ref_kl": ref_kl,
            "approx_kl": self.last_approx_kl,
            "clip_fraction": clip_fraction,
            "mean_step_std": self.last_mean_step_std,
            "mean_chain_norm": self.last_mean_chain_norm,
        }
        self.diagnostics.update(scalars)
        row: dict[str, float] = {**scalars, "iteration": float(step), "actor_updated": 1.0}
        self.history.append(row)

        console_parts = [
            f"{key}={scalars[key]:.4f}"
            for key in self.config.console_metrics
            if key in scalars
        ]
        if console_parts:
            logger.info("FlowGRPO iter {:3d} | {}", step, " | ".join(console_parts))

        if self.writer is not None:
            for key in self.config.tensorboard_metrics:
                if key in scalars:
                    self.writer.add_scalar(f"flow_grpo/{key}", scalars[key], step)
        return ref_kl, clip_fraction
