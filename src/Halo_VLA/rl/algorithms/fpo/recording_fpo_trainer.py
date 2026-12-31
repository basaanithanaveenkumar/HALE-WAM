"""FPO trainer wrapper recording episode history, diagnostics, and TensorBoard scalars."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
from loguru import logger

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.fpo.fpo_trainer import FPOTrainer
from Halo_VLA.rl.rollout.episode import Episode
from Halo_VLA.rl.vlm_reward.rollout_summary import RolloutSummary


class RecordingFPOTrainer(FPOTrainer):
    """:class:`FPOTrainer` plus ``history``, ``FlowRLDiagnosticsMetric``, and metric logging."""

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

    def update(self, episodes: list[Episode], train_actor: bool = True) -> tuple[float, float]:
        """Run one FPO update and record configured console/TensorBoard metrics."""
        ctx = (
            self.gpu_monitor.phase("rl_policy_update")
            if self.gpu_monitor is not None
            else nullcontext()
        )
        with ctx:
            critic_loss, clip_fraction = super().update(episodes, train_actor=train_actor)
        step = len(self.history)
        summary = self._summarize(episodes)
        row: dict[str, float] = {
            **summary,
            "iteration": float(step),
            "critic_loss": critic_loss,
            "clip_fraction": clip_fraction,
            "actor_updated": float(train_actor),
            **self.last_diagnostics,
        }
        self.diagnostics.update(
            {
                "critic_loss": critic_loss,
                "clip_fraction": clip_fraction,
                **self.last_diagnostics,
            }
        )
        self.history.append(row)
        console_parts = [
            f"{name}={row[name]:.4f}"
            for name in self.config.console_metrics
            if name in row
        ]
        if console_parts:
            logger.info("FPO step {} | {}", step, " | ".join(console_parts))
        if self.writer is not None:
            for name in self.config.tensorboard_metrics:
                if name in row:
                    self.writer.add_scalar(f"fpo/{name}", row[name], step)
        return critic_loss, clip_fraction
