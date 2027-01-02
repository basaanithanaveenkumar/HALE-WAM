"""GRPO trainer wrapper recording episode history and TensorBoard scalars."""

from __future__ import annotations

from contextlib import nullcontext

from Navik_VLA.rl.algorithms.grpo_trainer import GRPOTrainer
from Navik_VLA.rl.vlm_reward.judged_episode import JudgedEpisode
from Navik_VLA.rl.vlm_reward.rollout_summary import RolloutSummary


class RecordingGRPOTrainer(GRPOTrainer):
    """:class:`GRPOTrainer` plus ``history`` and optional TensorBoard logging."""

    def __init__(self, *args, writer=None, gpu_monitor=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.gpu_monitor = gpu_monitor
        self.history: list[dict[str, float]] = []

    def update(self, episodes: list[JudgedEpisode]) -> tuple[float, float]:
        ctx = self.gpu_monitor.phase("rl_policy_update") if self.gpu_monitor is not None else nullcontext()
        with ctx:
            ref_kl, clip_fraction = super().update(episodes)
        step = len(self.history)
        summary = RolloutSummary.of(episodes).as_dict()
        row = {
            **summary,
            "iteration": step,
            "ref_kl": ref_kl,
            "approx_kl": self.last_approx_kl,
            "clip_fraction": clip_fraction,
            "actor_updated": True,
        }
        self.history.append(row)
        if self.writer is not None:
            self.writer.add_scalar("grpo/judge_score", summary["judge_score"], step)
            self.writer.add_scalar("grpo/final_lift_cm", summary["final_lift"] * 100.0, step)
            self.writer.add_scalar("grpo/max_lift_cm", summary["max_lift"] * 100.0, step)
            self.writer.add_scalar("grpo/success_rate", summary["success_rate"], step)
            self.writer.add_scalar("grpo/ref_kl", ref_kl, step)
            self.writer.add_scalar("grpo/approx_kl", self.last_approx_kl, step)
            self.writer.add_scalar("grpo/clip_fraction", clip_fraction, step)
        return ref_kl, clip_fraction
