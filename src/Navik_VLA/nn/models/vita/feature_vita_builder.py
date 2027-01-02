"""Builds a :class:`FeatureVitaPolicy` that fits a frozen model's features."""

from __future__ import annotations

from Navik_VLA.core.config.sections.vita import VitaModelConfig
from Navik_VLA.evaluation.benchmark.episode_features import EpisodeFeatures
from Navik_VLA.nn.blocks.vita import (
    ActionEncoder,
    LatentFlow,
    SourceQFormer,
    TemporalActionDecoder,
    VelocityNetwork,
)
from Navik_VLA.nn.models.vita.feature_vita_policy import FeatureVitaPolicy


class FeatureVitaBuilder:
    """Sizes the head from the features; the rest comes from the configuration.

    Args:
        size: layer sizes. ``video_dim`` and ``text_dim`` are replaced by the feature width.
    """

    def __init__(self, size: VitaModelConfig) -> None:
        self.size = size

    def build(self, features: EpisodeFeatures) -> FeatureVitaPolicy:
        """A freshly initialised head, with the action scaling fitted to the recorded actions."""
        size = self.size
        width = features.memory.size(-1)
        horizon, action_dim = features.actions.shape[1:]
        # Scale every action value to [-1, 1] from its range over the real steps.
        real = features.actions[features.action_mask]  # [steps, A]
        low, high = real.min(0).values, real.max(0).values
        center, scale = (high + low) / 2, ((high - low) / 2).clamp_min(1e-3)
        return FeatureVitaPolicy(
            source=SourceQFormer(
                video_dim=width,
                text_dim=width,
                proprio_dim=features.state.size(-1),
                latent_dim=size.latent_dim,
                width=size.source_width,
                num_queries=size.num_queries,
                num_layers=size.source_layers,
                num_heads=size.source_heads,
                ffn_dim=size.source_ffn_dim,
            ),
            action_encoder=ActionEncoder(
                horizon, action_dim, size.latent_dim, size.encoder_hidden_dim
            ),
            action_decoder=TemporalActionDecoder(
                horizon, action_dim, size.latent_dim, size.decoder_channels
            ),
            velocity=VelocityNetwork(
                size.latent_dim,
                width=size.velocity_width,
                num_layers=size.velocity_layers,
                num_heads=size.velocity_heads,
                head_dim=size.velocity_head_dim,
                ffn_dim=size.velocity_ffn_dim,
                frequency_dim=size.frequency_dim,
            ),
            flow=LatentFlow(),
            action_center=center,
            action_scale=scale,
        )
