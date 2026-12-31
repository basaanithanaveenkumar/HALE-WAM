"""A2C: one gradient step per short rollout of many environments."""

from __future__ import annotations

import torch

from Halo_VLA.rl.mujoco.algorithms.a2c.a2c_config import A2CConfig
from Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm import OnPolicyAlgorithm
from Halo_VLA.rl.mujoco.registry import ALGORITHMS
from Halo_VLA.rl.mujoco.rollout.advantage import generalized_advantage
from Halo_VLA.rl.mujoco.rollout.rollout_batch import RolloutBatch


class A2C(OnPolicyAlgorithm):
    """Policy gradient weighted by the critic's n-step advantage, plus the critic's regression
    to the n-step return. Experience is used once; parallel environments decorrelate it."""

    config_class = A2CConfig
    config: A2CConfig

    def __init__(self, config, policy, value, device) -> None:
        super().__init__(config, policy, value, device)
        self._policy_optimizer = self._optimizer(policy.parameters(), config.policy_lr)
        self._value_optimizer = self._optimizer(value.parameters(), config.value_lr)

    def _optimizer(self, parameters, lr: float) -> torch.optim.Optimizer:
        c = self.config
        if c.optimizer == "rmsprop":
            return torch.optim.RMSprop(
                parameters, lr=lr, alpha=c.rmsprop_alpha, eps=c.optimizer_eps
            )
        return torch.optim.Adam(parameters, lr=lr, eps=c.optimizer_eps)

    @property
    def steps_per_env(self) -> int:
        return self.config.n_steps

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [self._policy_optimizer, self._value_optimizer]

    def update(self, batch: RolloutBatch) -> dict[str, float]:
        c = self.config
        advantages, returns = generalized_advantage(
            batch.rewards,
            batch.values,
            batch.next_values,
            batch.terminated,
            batch.episode_ends,
            c.gamma,
            c.gae_lambda,
        )
        advantages, returns = advantages.flatten(), returns.flatten()
        if c.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        obs = batch.observations.flatten(0, 1)

        distribution = self.policy.distribution(obs)
        log_probs = distribution.log_prob(batch.actions.flatten(0, 1))
        policy_loss = -(log_probs * advantages).mean()
        entropy = distribution.entropy().mean()
        value_loss = 0.5 * (self.value(obs) - returns).pow(2).mean()

        self._policy_optimizer.zero_grad()
        self._value_optimizer.zero_grad()
        (policy_loss - c.entropy_coef * entropy + c.value_coef * value_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
        torch.nn.utils.clip_grad_norm_(self.value.parameters(), c.max_grad_norm)
        self._policy_optimizer.step()
        self._value_optimizer.step()

        old_values = batch.values.flatten()
        return {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "entropy": float(entropy),
            "explained_variance": float(1 - (returns - old_values).var() / (returns.var() + 1e-8)),
            "std": float(self.policy.log_std.exp().mean()),
        }


ALGORITHMS.register_module(name="a2c")(A2C)
