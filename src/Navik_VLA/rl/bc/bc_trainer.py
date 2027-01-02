"""Fits the actor to the expert's actions and warm-starts the critic."""

from __future__ import annotations

from collections.abc import Callable

import torch
from loguru import logger

from Navik_VLA.core.device import resolve_device
from Navik_VLA.rl.config.bc_config import BCConfig
from Navik_VLA.rl.policy.actor import Actor
from Navik_VLA.rl.policy.critic import Critic
from Navik_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset


class BCTrainer:
    """Supervised training from a :class:`DemoDataset`."""

    def __init__(self, config: BCConfig, device: str | torch.device | None = None) -> None:
        self.config = config
        self.device = resolve_device(device)

    def train(self, demos: DemoDataset) -> tuple[Actor, Critic]:
        """Return the cloned actor and a critic that already predicts the demos' returns."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        obs = torch.from_numpy(demos.obs).to(self.device)  # [N, O]
        act = torch.from_numpy(demos.act).to(self.device)  # [N, A]
        returns = torch.from_numpy(demos.returns(cfg.gamma)).to(self.device)  # [N]

        # 1. Both networks normalise with the demo statistics.
        actor = Actor(obs.shape[1], act.shape[1]).to(self.device)
        critic = Critic(obs.shape[1]).to(self.device)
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
            for batch in torch.randperm(size, device=self.device).split(cfg.batch_size):
                loss = loss_fn(batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
            if epoch % 20 == 0 or epoch == cfg.epochs - 1:
                logger.info("BC {} epoch {:3d}  mse {:.5f}", name, epoch, total / size)
