"""RAM trainer wrapper recording episode history and config-selected metrics."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.ram.ram_trainer import RAMTrainer
from Halo_VLA.rl.rollout.episode import Episode
from Halo_VLA.rl.vlm_reward.rollout_summary import RolloutSummary


class RecordingRAMTrainer(RAMTrainer):
    """:class:`RAMTrainer` plus ``history``, diagnostics accumulator, and TensorBoard."""

    def __init__(
        self,
        *args: Any,
        writer: Any = None,
        gpu_monitor: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.gpu_monitor = gpu_monitor
        self.diagnostics = FlowRLDiagnosticsMetric()
        self.history: list[dict[str, float]] = []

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

    def update(self, episodes: list[Episode]) -> dict[str, float]:
        """Run one RAM update and record rollout summary and configured metrics."""
        ctx = (
            self.gpu_monitor.phase("rl_policy_update")
            if self.gpu_monitor is not None
            else nullcontext()
        )
        with ctx:
            metrics = super().update(episodes)
        step = len(self.history)
        summary = self._summarize(episodes)
        row: dict[str, float] = {
            **summary,
            **metrics,
            "iteration": float(step),
            "actor_updated": 1.0,
        }
        self.diagnostics.update(metrics)
        self.history.append(row)
        if self.writer is not None:
            for key in self.config.tensorboard_metrics:
                if key in row:
                    self.writer.add_scalar(f"ram/{key}", row[key], step)
        return metrics
