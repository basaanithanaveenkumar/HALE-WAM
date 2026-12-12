"""GRPO: PPO's clipped objective with group-relative advantages instead of a critic."""

from __future__ import annotations

import copy

import torch

from Halo_VLA.rl.mujoco.algorithms.grpo.group_advantage import group_advantages
from Halo_VLA.rl.mujoco.algorithms.grpo.grpo_config import GRPOConfig
from Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm import OnPolicyAlgorithm
from Halo_VLA.rl.mujoco.registry import ALGORITHMS
from Halo_VLA.rl.mujoco.rollout.episode import Episode


class GRPO(OnPolicyAlgorithm):
    """For each of ``groups_per_update`` starting states, play ``group_size`` episodes. An
    episode's advantage is how much better it did than its group, so no value network is
    needed; the update is PPO's clipped surrogate plus an optional KL penalty to a reference.

    Equal seeds give equal starting states (Gymnasium and the ALOHA / G1 scenes both reset
    deterministically from a seed), which is what makes the group a fair comparison.
    """

    config_class = GRPOConfig
    config: GRPOConfig
    collection = "episodes"

    def __init__(self, config, policy, value, device) -> None:
        super().__init__(config, policy, value, device)
        self._optimizer = torch.optim.Adam(policy.parameters(), lr=config.policy_lr)
        self.reference = copy.deepcopy(policy).requires_grad_(False)
        self._updates = 0

    @classmethod
    def needs_value(cls, config: GRPOConfig) -> bool:
        return False

    def episode_seeds(self, first_seed: int) -> list[int]:
        c = self.config
        return [first_seed + g for g in range(c.groups_per_update) for _ in range(c.group_size)]

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [self._optimizer]

    def update(self, episodes: list[Episode]) -> dict[str, float]:
        c = self.config
        # 1. Group the episodes by seed and score each against its group.
        groups: dict[int, list[Episode]] = {}
        for episode in episodes:
            groups.setdefault(episode.seed, []).append(episode)
        ordered = [e for group in groups.values() for e in group]
        advantages = torch.cat(
            [
                a
                for group in groups.values()
                for a in group_advantages(group, c.gamma, c.supervision, c.normalize_std, c.std_eps)
            ]
        )
        obs = torch.cat([e.observations for e in ordered])
        actions = torch.cat([e.actions for e in ordered])
        old_log_probs = torch.cat([e.log_probs for e in ordered])
        # weight of each step: 1/|o_i| per episode, then averaged over episodes
        if c.length_normalize:
            weights = torch.cat([torch.full((e.length,), 1.0 / e.length) for e in ordered])
            weights = weights.to(obs.device) / len(ordered)
        else:
            weights = torch.full((len(obs),), 1.0 / len(obs), device=obs.device)
        with torch.no_grad():
            reference_log_probs = self.reference.distribution(obs).log_prob(actions)

        # 2. Epochs of the clipped surrogate with the KL penalty, on the whole batch.
        for _ in range(c.epochs):
            distribution = self.policy.distribution(obs)
            log_probs = distribution.log_prob(actions)
            ratio = (log_probs - old_log_probs).exp()
            surrogate = torch.min(
                ratio * advantages, ratio.clamp(1 - c.clip_range, 1 + c.clip_range) * advantages
            )
            to_reference = reference_log_probs - log_probs  # k3 estimator of KL(new || ref)
            kl = to_reference.exp() - to_reference - 1
            entropy = distribution.entropy()
            loss = -(weights * (surrogate - c.kl_coef * kl + c.entropy_coef * entropy)).sum()
            self._optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
            self._optimizer.step()

        # 3. Refresh the reference when asked.
        self._updates += 1
        if c.reference_update_every and self._updates % c.reference_update_every == 0:
            self.reference.load_state_dict(self.policy.state_dict())

        returns = torch.tensor([e.total_reward for e in ordered])
        spread = [torch.tensor([e.total_reward for e in g]).std() for g in groups.values()]
        return {
            "loss": float(loss),
            "kl_to_reference": float((weights * kl).sum()),
            "clip_fraction": float(((ratio - 1).abs() > c.clip_range).float().mean()),
            "entropy": float(entropy.mean()),
            "mean_return": float(returns.mean()),
            "group_return_std": float(torch.stack(spread).mean()),
            "std": float(self.policy.log_std.exp().mean()),
        }

    def state_dict(self) -> dict:
        return {**super().state_dict(), "reference": self.reference.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.reference.load_state_dict(state["reference"])


ALGORITHMS.register_module(name="grpo")(GRPO)
