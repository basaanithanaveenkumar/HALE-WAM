"""Fits the actor to the expert's actions and warm-starts the critic."""

from __future__ import annotations

from collections.abc import Callable

import torch
from loguru import logger

from Halo_VLA.rl.bimanual.config.bc_config import BCConfig
from Halo_VLA.rl.bimanual.datagen.demo_dataset import DemoDataset
from Halo_VLA.rl.bimanual.policy.actor import Actor
from Halo_VLA.rl.bimanual.policy.critic import Critic


class BCTrainer:
    """Supervised training from a :class:`DemoDataset`."""

    def __init__(self, config: BCConfig) -> None:
        self.config = config

    def train(self, demos: DemoDataset) -> tuple[Actor, Critic]:
        """Return the cloned actor and a critic that already predicts the demos' returns."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        obs = torch.from_numpy(demos.obs)  # [N, O]
        act = torch.from_numpy(demos.act)  # [N, A]
        returns = torch.from_numpy(demos.returns(cfg.gamma))  # [N]

        # 1. Both networks normalise with the demo statistics.
        actor, critic = Actor(obs.shape[1], act.shape[1]), Critic(obs.shape[1])
        mu, sd = obs.mean(0), obs.std(0) + 1e-3
        actor.set_statistics(mu, sd)
        critic.set_statistics(mu, sd)

        # 2. Actor: mean-squared error to the expert action (log_std is left alone).
        self._fit("actor", actor.net.parameters(), len(obs),
                  lambda batch: ((actor(obs[batch]) - act[batch]) ** 2).mean())
        # 3. Critic: regress the discounted return, so PPO does not start with a random critic.
        self._fit("critic", critic.parameters(), len(obs),
                  lambda batch: ((critic(obs[batch]) - returns[batch]) ** 2).mean())
        return actor, critic

    def _fit(self, name: str, parameters, size: int, loss_fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        cfg = self.config
        optimizer = torch.optim.Adam(parameters, cfg.lr)
        for epoch in range(cfg.epochs):
            total = 0.0
            for batch in torch.randperm(size).split(cfg.batch_size):
                loss = loss_fn(batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            if epoch % 20 == 0 or epoch == cfg.epochs - 1:
                logger.info("BC {} epoch {:3d}  mse {:.5f}", name, epoch, total / size)
