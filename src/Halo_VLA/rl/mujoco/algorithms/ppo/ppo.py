"""PPO with the clipped surrogate objective."""

from __future__ import annotations

import torch

from Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm import OnPolicyAlgorithm
from Halo_VLA.rl.mujoco.algorithms.ppo.ppo_config import PPOConfig
from Halo_VLA.rl.mujoco.registry import ALGORITHMS
from Halo_VLA.rl.mujoco.rollout.advantage import generalized_advantage
from Halo_VLA.rl.mujoco.rollout.rollout_batch import RolloutBatch


def clipped_surrogate(
    log_probs: torch.Tensor, old_log_probs: torch.Tensor, advantages: torch.Tensor, clip: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(loss, clipped fraction)``: ``-mean(min(r A, clip(r, 1-e, 1+e) A))`` with
    ``r = exp(log_probs - old_log_probs)``."""
    ratio = (log_probs - old_log_probs).exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - clip, 1 + clip) * advantages
    fraction = ((ratio - 1).abs() > clip).float().mean()
    return -torch.min(unclipped, clipped).mean(), fraction


class PPO(OnPolicyAlgorithm):
    """Several epochs of minibatch updates on each rollout, kept close to the policy that
    collected it by clipping the probability ratio."""

    config_class = PPOConfig
    config: PPOConfig

    def __init__(self, config, policy, value, device) -> None:
        super().__init__(config, policy, value, device)
        self._policy_optimizer = torch.optim.Adam(
            policy.parameters(), lr=config.policy_lr, eps=config.adam_eps
        )
        self._value_optimizer = torch.optim.Adam(
            value.parameters(), lr=config.value_lr, eps=config.adam_eps
        )

    @property
    def steps_per_env(self) -> int:
        return self.config.n_steps

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [self._policy_optimizer, self._value_optimizer]

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        c = self.config
        # 1. Advantages once per rollout, with the value network that collected it.
        advantages, returns = generalized_advantage(
            batch.rewards,
            batch.values,
            batch.next_values,
            batch.terminated,
            batch.episode_ends,
            c.gamma,
            c.gae_lambda,
        )
        obs, actions = batch.observations.flatten(0, 1), batch.actions.flatten(0, 1)
        old_log_probs, old_values = batch.log_probs.flatten(), batch.values.flatten()
        advantages, returns = advantages.flatten(), returns.flatten()

        # 2. Epochs of shuffled minibatches; stop early if the policy moved too far.
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_fraction": 0.0}
        count, approx_kl = 0, 0.0
        for _ in range(c.epochs):
            epoch_kl = []
            for index in torch.randperm(len(obs), device=obs.device).split(c.minibatch_size):
                adv = advantages[index]
                if c.normalize_advantage and len(index) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                distribution = self.policy.distribution(obs[index])
                log_probs = distribution.log_prob(actions[index])
                policy_loss, fraction = clipped_surrogate(
                    log_probs, old_log_probs[index], adv, c.clip_range
                )
                entropy = distribution.entropy().mean()
                value_loss = self._value_loss(obs[index], old_values[index], returns[index])

                self._policy_optimizer.zero_grad()
                self._value_optimizer.zero_grad()
                loss = policy_loss - c.entropy_coef * entropy + c.value_coef * value_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), c.max_grad_norm)
                self._policy_optimizer.step()
                self._value_optimizer.step()

                with torch.no_grad():  # k3 estimator of KL(old || new)
                    log_ratio = log_probs - old_log_probs[index]
                    epoch_kl.append(float((log_ratio.exp() - 1 - log_ratio).mean()))
                for name, number in (
                    ("policy_loss", policy_loss),
                    ("value_loss", value_loss),
                    ("entropy", entropy),
                    ("clip_fraction", fraction),
                ):
                    totals[name] += float(number)
                count += 1
            approx_kl = sum(epoch_kl) / len(epoch_kl)
            if c.target_kl is not None and approx_kl > 1.5 * c.target_kl:
                break

        metrics = {name: total / count for name, total in totals.items()}
        variance = returns.var()
        metrics["approx_kl"] = approx_kl
        metrics["explained_variance"] = float(1 - (returns - old_values).var() / (variance + 1e-8))
        metrics["std"] = float(self.policy.log_std.exp().mean())
        return metrics

    def _value_loss(
        self, obs: torch.Tensor, old_values: torch.Tensor, returns: torch.Tensor
    ) -> torch.Tensor:
        values = self.value(obs)
        loss = (values - returns).pow(2)
        if self.config.clip_range_value is not None:
            limit = self.config.clip_range_value
            clipped = old_values + (values - old_values).clamp(-limit, limit)
            loss = torch.max(loss, (clipped - returns).pow(2))
        return 0.5 * loss.mean()


ALGORITHMS.register_module(name="ppo")(PPO)
