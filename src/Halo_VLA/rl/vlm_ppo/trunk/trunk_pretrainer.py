"""Behaviour cloning: trunk and actor head learn to copy the expert."""

from __future__ import annotations

import torch
from loguru import logger

from Halo_VLA.rl.bimanual.policy.actor import Actor
from Halo_VLA.rl.vlm_ppo.config.pretrain_config import PretrainConfig
from Halo_VLA.rl.vlm_ppo.trunk.demonstrations import Demonstrations
from Halo_VLA.rl.vlm_ppo.trunk.hale_trunk import HaleTrunk


class TrunkPretrainer:
    """Mean-squared error between the actor's mean action and the expert's."""

    def __init__(self, config: PretrainConfig, device: str) -> None:
        self.config, self.device = config, device

    def train(self, trunk: HaleTrunk, actor: Actor, demos: Demonstrations) -> float:
        """Train both in place and return the last epoch's error; the trunk ends up frozen."""
        cfg = self.config
        torch.manual_seed(cfg.seed)
        images = torch.from_numpy(demos.images)
        states = torch.from_numpy(demos.states)
        actions = torch.from_numpy(demos.actions)
        trunk.set_state_statistics(states.mean(0), states.std(0) + 1e-3)
        trunk.to(self.device).train()
        actor.to(self.device).train()
        parameters = [*trunk.parameters(), *actor.net.parameters()]
        optimizer = torch.optim.AdamW(parameters, cfg.lr)
        steps = cfg.epochs * ((len(demos) + cfg.batch_size - 1) // cfg.batch_size)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

        error = float("nan")
        for epoch in range(cfg.epochs):
            total = 0.0
            for batch in torch.randperm(len(demos)).split(cfg.batch_size):
                features = trunk(images[batch].to(self.device), states[batch].to(self.device))
                loss = ((actor(features) - actions[batch].to(self.device)) ** 2).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                optimizer.step()
                schedule.step()
                total += loss.item() * len(batch)
            error = total / len(demos)
            logger.info("BC epoch {:2d}/{}  action mse {:.5f}", epoch + 1, cfg.epochs, error)

        trunk.eval().requires_grad_(False)
        actor.to("cpu").eval()
        return error
