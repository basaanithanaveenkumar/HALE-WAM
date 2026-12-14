"""The repository's PPO trainer, keeping one row of numbers per iteration."""

from __future__ import annotations

from Halo_VLA.rl.algorithms.ppo_trainer import PPOTrainer
from Halo_VLA.rl.vlm_reward.judged_episode import JudgedEpisode
from Halo_VLA.rl.vlm_reward.rollout_summary import RolloutSummary


class RecordingPPOTrainer(PPOTrainer):
    """:class:`PPOTrainer` plus ``history`` and optional TensorBoard logging."""

    def __init__(self, *args, writer=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.writer = writer
        self.history: list[dict[str, float]] = []

    def update(self, episodes: list[JudgedEpisode], train_actor: bool) -> tuple[float, float]:
        critic_loss, clip_fraction = super().update(episodes, train_actor)
        step = len(self.history)
        summary = RolloutSummary.of(episodes).as_dict()
        row = {
            **summary,
            "iteration": step,
            "critic_loss": critic_loss,
            "approx_kl": self.last_approx_kl,
            "clip_fraction": clip_fraction,
            "actor_updated": train_actor,
        }
        self.history.append(row)
        if self.writer is not None:
            self.writer.add_scalar("ppo/judge_score", summary["judge_score"], step)
            self.writer.add_scalar("ppo/final_lift_cm", summary["final_lift"] * 100.0, step)
            self.writer.add_scalar("ppo/max_lift_cm", summary["max_lift"] * 100.0, step)
            self.writer.add_scalar("ppo/success_rate", summary["success_rate"], step)
            self.writer.add_scalar("ppo/critic_loss", critic_loss, step)
            self.writer.add_scalar("ppo/approx_kl", self.last_approx_kl, step)
            self.writer.add_scalar("ppo/clip_fraction", clip_fraction, step)
        return critic_loss, clip_fraction
