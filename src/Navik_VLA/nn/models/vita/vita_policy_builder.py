"""Builds a toy-sized VITA policy from its configuration."""

from __future__ import annotations

from Navik_VLA.core.config.sections.vita import VitaToyConfig
from Navik_VLA.data.datasets.toy_dots import DotReachTask
from Navik_VLA.nn.blocks.vita import (
    ActionEncoder,
    LatentFlow,
    SourceQFormer,
    TemporalActionDecoder,
    VelocityNetwork,
)
from Navik_VLA.nn.models.vita.toy_text_encoder import ToyTextEncoder
from Navik_VLA.nn.models.vita.toy_vision_encoder import ToyVisionEncoder
from Navik_VLA.nn.models.vita.vita_policy import VitaPolicy


class VitaPolicyBuilder:
    """One place that turns a :class:`VitaToyConfig` into the model.

    Args:
        config: the run configuration.
    """

    def __init__(self, config: VitaToyConfig) -> None:
        self.config = config

    def build(self) -> VitaPolicy:
        """A freshly initialised policy for the toy task."""
        run, size = self.config, self.config.model
        task = DotReachTask(run.horizon, run.image_size)
        return VitaPolicy(
            vision=ToyVisionEncoder(task.STATE_DIM, size.video_dim),
            text=ToyTextEncoder(task.VOCABULARY, size.text_dim),
            source=SourceQFormer(
                video_dim=size.video_dim,
                text_dim=size.text_dim,
                proprio_dim=task.STATE_DIM,
                latent_dim=size.latent_dim,
                width=size.source_width,
                num_queries=size.num_queries,
                num_layers=size.source_layers,
                num_heads=size.source_heads,
                ffn_dim=size.source_ffn_dim,
            ),
            action_encoder=ActionEncoder(
                run.horizon, task.ACTION_DIM, size.latent_dim, size.encoder_hidden_dim
            ),
            action_decoder=TemporalActionDecoder(
                run.horizon, task.ACTION_DIM, size.latent_dim, size.decoder_channels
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
        )
