"""Whole episodes from chosen seeds, for REINFORCE and GRPO."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch

from Halo_VLA.rl.mujoco.networks.gaussian_policy import GaussianPolicy
from Halo_VLA.rl.mujoco.normalization.observation_normalizer import ObservationNormalizer
from Halo_VLA.rl.mujoco.rollout.episode import Episode


class EpisodeCollector:
    """Plays one episode per seed, ``len(envs)`` at a time. Rewards stay raw: these
    algorithms normalise their advantages themselves.

    Args:
        envs: built environments.
        policy: samples the actions.
        normalizer: observation scaling; learns while collecting.
        device: where the policy is.
    """

    def __init__(
        self,
        envs: list[gym.Env],
        policy: GaussianPolicy,
        normalizer: ObservationNormalizer,
        device: torch.device,
    ) -> None:
        self.envs, self.policy, self.normalizer, self.device = envs, policy, normalizer, device
        self.finished: list[dict] = []

    def collect(self, seeds: list[int]) -> list[Episode]:
        """One episode for every seed, in the order given."""
        episodes: list[Episode] = []
        for start in range(0, len(seeds), len(self.envs)):
            episodes += self._wave(seeds[start : start + len(self.envs)])
        self.finished += [
            {"return": e.total_reward, "length": e.length, "success": e.success} for e in episodes
        ]
        return episodes

    def pop_finished(self) -> list[dict]:
        finished, self.finished = self.finished, []
        return finished

    def _wave(self, seeds: list[int]) -> list[Episode]:
        """Run ``len(seeds)`` episodes side by side until all have ended."""
        envs = self.envs[: len(seeds)]
        raw = np.stack([env.reset(seed=seed)[0] for env, seed in zip(envs, seeds, strict=True)])
        records = [{"obs": [], "act": [], "logp": [], "rew": []} for _ in envs]
        done = [None] * len(envs)  # (terminated, success) once ended
        while any(d is None for d in done):
            active = [i for i, d in enumerate(done) if d is None]
            seen = self.normalizer(raw[active], update=True)
            actions, log_probs = self.policy.act(torch.as_tensor(seen, device=self.device))
            for row, i in enumerate(active):
                observation, reward, terminated, truncated, info = envs[i].step(
                    actions[row].cpu().numpy()
                )
                record = records[i]
                record["obs"].append(seen[row])
                record["act"].append(actions[row])
                record["logp"].append(log_probs[row])
                record["rew"].append(float(reward))
                raw[i] = observation
                if terminated or truncated:
                    done[i] = (bool(terminated), bool(info.get("is_success", False)))
        return [
            Episode(
                observations=torch.as_tensor(np.stack(r["obs"]), device=self.device),
                actions=torch.stack(r["act"]),
                log_probs=torch.stack(r["logp"]),
                rewards=torch.tensor(r["rew"], dtype=torch.float32, device=self.device),
                seed=seed,
                terminated=d[0],
                success=d[1],
            )
            for r, d, seed in zip(records, done, seeds, strict=True)
        ]
