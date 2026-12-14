"""The repository's PPO trainer, keeping one row of numbers per iteration."""

from __future__ import annotations

from Halo_VLA.rl.bimanual.ppo.ppo_trainer import PPOTrainer
from Halo_VLA.rl.vlm_ppo.rollout.judged_episode import JudgedEpisode
from Halo_VLA.rl.vlm_ppo.rollout.rollout_summary import RolloutSummary


class RecordingPPOTrainer(PPOTrainer):
    """:class:`PPOTrainer` plus ``history``, which the plots are drawn from."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.history: list[dict[str, float]] = []

    def update(self, episodes: list[JudgedEpisode], train_actor: bool) -> tuple[float, float]:
        critic_loss, clip_fraction = super().update(episodes, train_actor)
        self.history.append(
            {
                **RolloutSummary.of(episodes).as_dict(),
                "iteration": len(self.history),
                "critic_loss": critic_loss,
                "clip_fraction": clip_fraction,
                "actor_updated": train_actor,
            }
        )
        return critic_loss, clip_fraction
