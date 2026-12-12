"""Fixed-length rollouts for PPO, A2C and TRPO."""

from __future__ import annotations

import numpy as np
import torch

from Halo_VLA.rl.mujoco.envs.env_pool import EnvPool
from Halo_VLA.rl.mujoco.networks.gaussian_policy import GaussianPolicy
from Halo_VLA.rl.mujoco.networks.value_network import ValueNetwork
from Halo_VLA.rl.mujoco.normalization.observation_normalizer import ObservationNormalizer
from Halo_VLA.rl.mujoco.normalization.reward_scaler import RewardScaler
from Halo_VLA.rl.mujoco.rollout.rollout_batch import RolloutBatch


class StepCollector:
    """Runs every environment for ``steps_per_env`` steps; episodes continue across calls.

    Args:
        pool: the environments.
        policy, value: the networks; ``value`` may be ``None``.
        normalizer, scaler: observation and reward scaling; both learn while collecting.
        steps_per_env: ``T`` of every batch.
        device: where the networks are.
    """

    def __init__(
        self,
        pool: EnvPool,
        policy: GaussianPolicy,
        value: ValueNetwork | None,
        normalizer: ObservationNormalizer,
        scaler: RewardScaler,
        steps_per_env: int,
        device: torch.device,
    ) -> None:
        self.pool, self.policy, self.value = pool, policy, value
        self.normalizer, self.scaler = normalizer, scaler
        self.steps_per_env, self.device = steps_per_env, device
        self._raw = pool.reset()

    def collect(self) -> RolloutBatch:
        steps, envs = self.steps_per_env, len(self.pool.envs)
        observations, actions, log_probs, rewards = [], [], [], []
        terminated, ends = np.zeros((steps, envs), bool), np.zeros((steps, envs), bool)
        finals: list[tuple[int, int, np.ndarray]] = []  # (t, env, last observation of an episode)
        for t in range(steps):
            # 1. Act on the normalised observation; the statistics learn from it.
            seen = self.normalizer(self._raw, update=True)
            action, log_prob = self.policy.act(torch.as_tensor(seen, device=self.device))
            step = self.pool.step(action.cpu().numpy())
            # 2. Record; keep the final observation of each ended episode for its value.
            observations.append(seen)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(self.scaler(step.rewards, step.ended))
            terminated[t], ends[t] = step.terminated, step.ended
            finals += [(t, i, step.final_observations[i]) for i in np.flatnonzero(step.ended)]
            self._raw = step.observations

        obs = torch.as_tensor(np.stack(observations), device=self.device)
        values, next_values = self._values(obs, finals)
        return RolloutBatch(
            observations=obs,
            actions=torch.stack(actions),
            log_probs=torch.stack(log_probs),
            rewards=torch.as_tensor(np.stack(rewards), device=self.device),
            values=values,
            next_values=next_values,
            terminated=torch.as_tensor(terminated, device=self.device),
            episode_ends=torch.as_tensor(ends, device=self.device),
        )

    @torch.no_grad()
    def _values(self, obs: torch.Tensor, finals: list) -> tuple[torch.Tensor, torch.Tensor]:
        """``V`` of every observation, and of the state after every step."""
        steps, envs = obs.shape[:2]
        if self.value is None:
            zeros = torch.zeros(steps, envs, device=self.device)
            return zeros, zeros.clone()
        values = self.value(obs.flatten(0, 1)).view(steps, envs)
        last = self.normalizer(self._raw)
        next_values = torch.cat(
            [values[1:], self.value(torch.as_tensor(last, device=self.device))[None]]
        )
        if finals:
            ended = np.stack([f[2] for f in finals])
            final_values = self.value(torch.as_tensor(self.normalizer(ended), device=self.device))
            for (t, i, _), v in zip(finals, final_values, strict=True):
                next_values[t, i] = v
        return values, next_values
