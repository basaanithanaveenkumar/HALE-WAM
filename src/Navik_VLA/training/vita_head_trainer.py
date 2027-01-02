"""Trains a VITA action head on cached features of a frozen model."""

from __future__ import annotations

import torch
from loguru import logger

from Navik_VLA.core.config.sections.vita import VitaTrainConfig
from Navik_VLA.core.exceptions import ModelStateError
from Navik_VLA.evaluation.benchmark.episode_features import EpisodeFeatures
from Navik_VLA.losses.objectives.vita_loss import VitaLoss
from Navik_VLA.nn.models.vita.feature_vita_policy import FeatureVitaPolicy


class VitaHeadTrainer:
    """The same recipe as the toy trainer, with batches drawn from the cached moments.

    Args:
        policy: the head.
        features: the episode's features, on the training device.
        config: steps, batch size, optimiser and loss weights.
    """

    def __init__(
        self, policy: FeatureVitaPolicy, features: EpisodeFeatures, config: VitaTrainConfig
    ) -> None:
        self.policy, self.features, self.config = policy, features, config
        self.loss = VitaLoss(
            config.fm_weight, config.ae_weight, config.fla_weight, config.rollout_steps
        )

    def train(self) -> list[dict[str, float]]:
        """Run every step; returns the logged losses.

        Raises:
            ModelStateError: when the loss stops being finite.
        """
        config = self.config
        optimizer = torch.optim.AdamW(
            self.policy.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, config.steps, eta_min=config.min_learning_rate
        )
        device = self.features.actions.device
        self.policy.to(device).train()
        history = []
        for step in range(1, config.steps + 1):
            # 1. A random batch of moments, actions scaled, padded steps marked.
            rows = torch.randint(0, len(self.features), (config.batch_size,), device=device)
            batch = self.features.select(rows)
            batch["actions"] = self.policy.normalise(batch["actions"])
            batch["action_is_pad"] = ~batch["action_mask"]
            # 2. The usual update.
            total, parts = self.loss(self.policy, batch)
            if not torch.isfinite(total):
                raise ModelStateError(f"loss is not finite at step {step}: {parts}")
            optimizer.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), config.grad_clip)
            optimizer.step()
            schedule.step()
            if step % config.log_every == 0 or step == config.steps:
                history.append({"step": step, **parts})
                logger.info(
                    "step {}: fm {:.4f}  ae {:.4f}  fla {:.4f}",
                    step,
                    parts["fm"],
                    parts["ae"],
                    parts["fla"],
                )
        return history
