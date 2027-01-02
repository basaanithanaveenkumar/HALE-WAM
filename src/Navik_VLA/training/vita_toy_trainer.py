"""Trains a VITA policy on the toy task."""

from __future__ import annotations

import torch
from loguru import logger

from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.data.datasets.toy_dots import DotReachTask
from Navik_VLA.nn.models.vita import VitaLoss, VitaPolicy


class VitaToyTrainer:
    """AdamW with a cosine schedule, fresh random batches, gradient clipping.

    Args:
        policy: the model.
        loss: the three action losses.
        task: where batches come from.
        batch_size, steps, learning_rate, min_learning_rate, weight_decay, grad_clip: the usual.
        log_every: steps between log lines.
        device: where to train.
    """

    def __init__(
        self,
        policy: VitaPolicy,
        loss: VitaLoss,
        task: DotReachTask,
        *,
        batch_size: int = 128,
        steps: int = 3000,
        learning_rate: float = 1e-3,
        min_learning_rate: float = 1e-5,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
        log_every: int = 500,
        device: str = "cpu",
    ) -> None:
        self.policy, self.loss, self.task = policy.to(device), loss, task
        self.batch_size, self.steps, self.grad_clip, self.log_every = (
            batch_size,
            steps,
            grad_clip,
            log_every,
        )
        self.device = device
        self.optimizer = torch.optim.AdamW(
            policy.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, steps, eta_min=min_learning_rate
        )

    def train(self) -> list[dict[str, float]]:
        """Run every step; returns the logged losses.

        Raises:
            ModelStateError: when the loss stops being finite.
        """
        self.policy.train()
        history = []
        for step in range(1, self.steps + 1):
            batch = {
                name: value.to(self.device)
                for name, value in self.task.batch(self.batch_size).items()
            }
            total, parts = self.loss(self.policy, batch)
            if not torch.isfinite(total):
                raise ModelStateError(f"loss is not finite at step {step}: {parts}")
            self.optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.grad_clip)
            self.optimizer.step()
            self.schedule.step()
            if step % self.log_every == 0 or step == self.steps:
                history.append({"step": step, **parts})
                logger.info(
                    "step {}: fm {:.4f}  ae {:.4f}  fla {:.4f}",
                    step,
                    parts["fm"],
                    parts["ae"],
                    parts["fla"],
                )
        return history
