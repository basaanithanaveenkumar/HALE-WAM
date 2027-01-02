"""Trains a fresh copy of the model's flow-matching action head on cached features."""

from __future__ import annotations

import torch

from Navik_VLA.core.config.sections.vita import VitaTrainConfig
from Navik_VLA.evaluation.benchmark.episode_features import EpisodeFeatures
from Navik_VLA.nn.blocks.heads.flow_action_decoder import FlowActionDecoder
from Navik_VLA.nn.models.navik_vla import NavikVLM


class FlowHeadTrainer:
    """A control for the VITA head: same frozen features, steps, batch size and optimiser.

    The model's own loss and sampler are used, with its head swapped for a freshly initialised
    one of the same shape.

    Args:
        model: the frozen model; it keeps its original head after :meth:`train`.
        features: the episode's features.
        config: steps, batch size and optimiser settings (the VITA loss weights do not apply).
    """

    def __init__(self, model: NavikVLM, features: EpisodeFeatures, config: VitaTrainConfig) -> None:
        self.model, self.features, self.config = model, features, config

    def _fresh_head(self) -> FlowActionDecoder:
        trained = self.model.flow_matching_action_decoder
        return FlowActionDecoder(
            trained.action_dim_flat,
            trained.obs_dim,
            trained.hidden_dim,
            trained.time_embed_dim,
            trained.prediction,
            chunk_size=trained.chunk_size,
            action_dim=trained.action_dim,
            num_layers=trained.num_layers,
            num_heads=trained.num_heads,
            mlp_ratio=trained.mlp_ratio,
            dropout=trained.dropout,
        ).to(self.features.actions.device)

    def train(self) -> FlowActionDecoder:
        """The trained replacement head."""
        config, original = self.config, self.model.flow_matching_action_decoder
        head = self._fresh_head().train()
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, config.steps, eta_min=config.min_learning_rate
        )
        device = self.features.actions.device
        self.model.flow_matching_action_decoder = head
        try:
            for _ in range(config.steps):
                rows = torch.randint(0, len(self.features), (config.batch_size,), device=device)
                batch = self.features.select(rows)
                loss = self.model.compute_flow_loss(
                    batch["action_hiddens"], batch["actions"], batch["action_mask"]
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), config.grad_clip)
                optimizer.step()
                schedule.step()
        finally:
            self.model.flow_matching_action_decoder = original
        return head.eval()
