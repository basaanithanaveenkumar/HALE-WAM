"""ReinFlow trainer wrapper recording diagnostics, history, and TensorBoard scalars."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
from loguru import logger

from Halo_VLA.metrics.diagnostics.flow_rl_diagnostics_metric import FlowRLDiagnosticsMetric
from Halo_VLA.rl.algorithms.reinflow.reinflow_trainer import ReinFlowTrainer
from Halo_VLA.rl.rollout.episode import Episode
from Halo_VLA.rl.vlm_reward.rollout_summary import RolloutSummary


class RecordingReinFlowTrainer(ReinFlowTrainer):
    """:class:`ReinFlowTrainer` plus ``history``, ``FlowRLDiagnosticsMetric``, and TensorBoard."""

    def __init__(self, *args: Any, writer: Any = None, gpu_monitor: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.gpu_monitor = gpu_monitor
        self.history: list[dict[str, float]] = []
        self.diagnostics = FlowRLDiagnosticsMetric()

    def update(self, episodes: list[Episode], train_actor: bool = True) -> tuple[float, float]:
        """Run one ReinFlow update, accumulate diagnostics, and emit configured metrics."""
        ctx = self.gpu_monitor.phase("rl_policy_update") if self.gpu_monitor is not None else nullcontext()
        with ctx:
            critic_loss, clip_fraction = super().update(episodes, train_actor)

        step = len(self.history)
        summary = self._summarize(episodes)
        row: dict[str, float] = {
            **summary,
            **self.last_metrics,
            "iteration": float(step),
            "critic_loss": critic_loss,
            "approx_kl": self.last_approx_kl,
            "clip_fraction": clip_fraction,
            "actor_updated": float(train_actor),
        }
        self.history.append(row)
        self.diagnostics.update(row)
        self._log_console(step, row)
        self._log_tensorboard(step, row)
        return critic_loss, clip_fraction

    @staticmethod
    def _summarize(episodes: list[Episode]) -> dict[str, float]:
        """Summarize either judged VLM episodes or plain simulated episodes."""
        if episodes and hasattr(episodes[0], "scores") and hasattr(episodes[0], "lifts"):
            return RolloutSummary.of(episodes).as_dict()  # type: ignore[arg-type]
        return {
            "success_rate": float(np.mean([e.success for e in episodes])),
            "episodes": float(len(episodes)),
        }

    def _log_console(self, step: int, row: dict[str, float]) -> None:
        """Emit only config-selected ``console_metrics`` to loguru."""
        parts = [
            f"{key}={row[key]:.4f}"
            for key in self.config.console_metrics
            if key in row
        ]
        if parts:
            logger.info("reinflow iter {:3d} | {}", step, " | ".join(parts))

    def _log_tensorboard(self, step: int, row: dict[str, float]) -> None:
        """Emit only config-selected ``tensorboard_metrics`` to TensorBoard."""
        if self.writer is None:
            return
        for key in self.config.tensorboard_metrics:
            if key in row:
                self.writer.add_scalar(f"reinflow/{key}", row[key], step)
