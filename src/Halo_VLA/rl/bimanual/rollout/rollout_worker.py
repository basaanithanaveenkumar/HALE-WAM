"""Plays episodes with one environment and one copy of the policy."""

from __future__ import annotations

import numpy as np
import torch

from Halo_VLA.rl.bimanual.policy.actor import Actor
from Halo_VLA.rl.bimanual.rollout.episode import Episode
from Halo_VLA.rl.bimanual.sim.bimanual_env import BimanualEnv


class RolloutWorker:
    """Turns policy weights and seeds into episodes."""

    def __init__(self, env: BimanualEnv) -> None:
        self.env = env
        self.actor = Actor(env.OBS_DIM, env.ACT_DIM)

    def run(self, weights: dict[str, torch.Tensor], seeds: list[int], explore: bool) -> list[Episode]:
        """One episode per seed; ``explore`` samples actions, otherwise the mean is used."""
        self.actor.load_state_dict(weights)
        return [self._episode(seed, explore) for seed in seeds]

    def _episode(self, seed: int, explore: bool) -> Episode:
        # The seed fixes both the bar position and the exploration noise.
        torch.manual_seed(seed)
        obs = self.env.reset(np.random.default_rng(seed))
        observations, actions, log_probs, rewards = [], [], [], []
        done = truncated = False
        while not (done or truncated):
            with torch.no_grad():
                dist = self.actor.distribution(torch.from_numpy(obs))
                action = dist.sample() if explore else dist.mean
                log_prob = dist.log_prob(action).sum().item()
            observations.append(obs)
            actions.append(action.numpy())
            log_probs.append(log_prob)
            obs, reward, done, truncated = self.env.step(action.numpy())
            rewards.append(reward)
        return Episode(np.array(observations), obs, np.array(actions), np.array(log_probs),
                       np.array(rewards), done)
