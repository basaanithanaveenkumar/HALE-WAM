"""REINFORCE: raise the log-probability of each action in proportion to the return it got."""

from __future__ import annotations

import torch

from Halo_VLA.rl.mujoco.algorithms.on_policy_algorithm import OnPolicyAlgorithm
from Halo_VLA.rl.mujoco.algorithms.reinforce.reinforce_config import REINFORCEConfig
from Halo_VLA.rl.mujoco.registry import ALGORITHMS
from Halo_VLA.rl.mujoco.rollout.advantage import discounted_returns
from Halo_VLA.rl.mujoco.rollout.episode import Episode


def episode_returns(episode: Episode, gamma: float, reward_to_go: bool) -> torch.Tensor:
    """The weight of every step ``[T]``: the discounted return from that step on, or the
    discounted return of the whole episode."""
    returns = discounted_returns(episode.rewards, gamma)
    return returns if reward_to_go else returns[:1].expand_as(returns)


class REINFORCE(OnPolicyAlgorithm):
    """``grad = mean(grad log pi(a|s) * (G - b))`` over complete episodes, one step per batch.

    Episodes cut by the time limit are treated as finished (no bootstrap), as in the original
    algorithm."""

    config_class = REINFORCEConfig
    config: REINFORCEConfig
    collection = "episodes"

    def __init__(self, config, policy, value, device) -> None:
        super().__init__(config, policy, value, device)
        self._policy_optimizer = torch.optim.Adam(policy.parameters(), lr=config.policy_lr)
        self._value_optimizer = None
        if value is not None:
            self._value_optimizer = torch.optim.Adam(value.parameters(), lr=config.value_lr)
        self._average: float | None = None

    @classmethod
    def needs_value(cls, config: REINFORCEConfig) -> bool:
        return config.baseline == "value"

    def episode_seeds(self, first_seed: int) -> list[int]:
        return list(range(first_seed, first_seed + self.config.episodes_per_update))

    @property
    def optimizers(self) -> list[torch.optim.Optimizer]:
        return [o for o in (self._policy_optimizer, self._value_optimizer) if o is not None]

    def update(self, episodes: list[Episode]) -> dict[str, float]:
        c = self.config
        obs = torch.cat([e.observations for e in episodes])
        actions = torch.cat([e.actions for e in episodes])
        returns = torch.cat([episode_returns(e, c.gamma, c.reward_to_go) for e in episodes])

        # 1. Advantage = return - baseline.
        advantages = returns - self._baseline(obs, returns)
        if c.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 2. One policy-gradient step on all the episodes.
        distribution = self.policy.distribution(obs)
        policy_loss = -(distribution.log_prob(actions) * advantages).mean()
        entropy = distribution.entropy().mean()
        self._policy_optimizer.zero_grad()
        (policy_loss - c.entropy_coef * entropy).backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
        self._policy_optimizer.step()

        metrics = {
            "policy_loss": float(policy_loss),
            "entropy": float(entropy),
            "mean_return": float(returns.mean()),
            "std": float(self.policy.log_std.exp().mean()),
        }
        if self.value is not None:
            metrics["value_loss"] = self._fit_value(obs, returns)
        return metrics

    @torch.no_grad()
    def _baseline(self, obs: torch.Tensor, returns: torch.Tensor) -> torch.Tensor | float:
        c = self.config
        if c.baseline == "value":
            return self.value(obs)
        if c.baseline == "moving_average":
            mean = float(returns.mean())
            baseline = mean if self._average is None else self._average
            # updated after use, so a batch's own returns never form its baseline
            self._average = (
                mean
                if self._average is None
                else (c.baseline_momentum * self._average + (1 - c.baseline_momentum) * mean)
            )
            return baseline
        return 0.0

    def _fit_value(self, obs: torch.Tensor, returns: torch.Tensor) -> float:
        c, losses = self.config, []
        for _ in range(c.value_epochs):
            for index in torch.randperm(len(obs), device=obs.device).split(c.value_minibatch_size):
                loss = 0.5 * (self.value(obs[index]) - returns[index]).pow(2).mean()
                self._value_optimizer.zero_grad()
                loss.backward()
                self._value_optimizer.step()
                losses.append(float(loss))
        return sum(losses) / len(losses)


ALGORITHMS.register_module(name="reinforce")(REINFORCE)
