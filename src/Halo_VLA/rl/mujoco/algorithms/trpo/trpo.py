"""TRPO: a natural-gradient step as large as a KL trust region allows."""

from __future__ import annotations

import torch
from torch.distributions import Independent, Normal, kl_divergence
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm import OnPolicyAlgorithm
from Halo_VLA.rl.mujoco.algorithms.trpo.conjugate_gradient import conjugate_gradient
from Halo_VLA.rl.mujoco.algorithms.trpo.trpo_config import TRPOConfig
from Halo_VLA.rl.mujoco.registry import ALGORITHMS
from Halo_VLA.rl.mujoco.rollout.advantage import generalized_advantage
from Halo_VLA.rl.mujoco.rollout.rollout_batch import RolloutBatch


class TRPO(OnPolicyAlgorithm):
    """Maximise the surrogate ``E[r A]`` subject to ``mean KL(old || new) <= max_kl``:
    conjugate gradient gives the direction ``F^-1 g``, the step is scaled to the KL bound and a
    backtracking line search checks it. The value network is fitted separately with Adam."""

    config_class = TRPOConfig
    config: TRPOConfig

    def __init__(self, config, policy, value, device) -> None:
        super().__init__(config, policy, value, device)
        self._params = list(policy.parameters())
        self._value_optimizer = torch.optim.Adam(value.parameters(), lr=config.value_lr)

    @property
    def steps_per_env(self) -> int:
        return self.config.n_steps

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [self._value_optimizer]  # the policy step has no optimizer state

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
        obs, actions = batch.observations.flatten(0, 1), batch.actions.flatten(0, 1)
        old_log_probs, advantages = batch.log_probs.flatten(), advantages.flatten()
        if c.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        with torch.no_grad():
            old = self.policy.distribution(obs)
            old = Independent(Normal(old.mean, old.stddev), 1)  # frozen copy

        def surrogate() -> torch.Tensor:
            distribution = self.policy.distribution(obs)
            ratio = (distribution.log_prob(actions) - old_log_probs).exp()
            return (ratio * advantages).mean() + c.entropy_coef * distribution.entropy().mean()

        def mean_kl() -> torch.Tensor:
            return kl_divergence(old, self.policy.distribution(obs)).mean()

        def fisher_vector(vector: torch.Tensor) -> torch.Tensor:
            grads = torch.autograd.grad(mean_kl(), self._params, create_graph=True)
            flat = torch.cat([g.reshape(-1) for g in grads])
            second = torch.autograd.grad(flat @ vector, self._params)
            return torch.cat([g.reshape(-1) for g in second]) + c.cg_damping * vector

        # 1. Gradient of the surrogate, and the natural direction F^-1 g.
        objective = surrogate()
        gradient = torch.cat([g.reshape(-1) for g in torch.autograd.grad(objective, self._params)])
        direction = conjugate_gradient(fisher_vector, gradient, c.cg_iterations)
        # 2. Largest step with 0.5 s^T F s = max_kl.
        curvature = 0.5 * direction @ fisher_vector(direction)
        step = direction * torch.sqrt(c.max_kl / (curvature + 1e-10))
        expected = float(gradient @ step)
        accepted, kl, improvement = self._line_search(step, expected, objective, surrogate, mean_kl)

        value_loss = self._fit_value(obs, returns.flatten())
        return {
            "surrogate": float(objective),
            "improvement": improvement,
            "kl": kl,
            "step_accepted": float(accepted),
            "value_loss": value_loss,
            "std": float(self.policy.log_std.exp().mean()),
        }

    @torch.no_grad()
    def _line_search(self, step, expected, objective, surrogate, mean_kl):
        """Shrink the step until it keeps the KL bound and improves enough; else keep the old
        parameters. Returns ``(accepted, kl, improvement)``."""
        c, start = self.config, parameters_to_vector(self._params).detach().clone()
        for k in range(c.line_search_steps):
            fraction = c.line_search_shrink**k
            vector_to_parameters(start + fraction * step, self._params)
            kl, improvement = float(mean_kl()), float(surrogate() - objective)
            if (
                kl <= c.max_kl
                and improvement > 0
                and improvement > c.accept_ratio * expected * fraction
            ):
                return True, kl, improvement
        vector_to_parameters(start, self._params)
        return False, 0.0, 0.0

    def _fit_value(self, obs: torch.Tensor, returns: torch.Tensor) -> float:
        c, losses = self.config, []
        for _ in range(c.value_epochs):
            for index in torch.randperm(len(obs), device=obs.device).split(c.value_minibatch_size):
                loss = 0.5 * (self.value(obs[index]) - returns[index]).pow(2).mean()
                self._value_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), c.max_grad_norm)
                self._value_optimizer.step()
                losses.append(float(loss))
        return sum(losses) / len(losses)


ALGORITHMS.register_module(name="trpo")(TRPO)
