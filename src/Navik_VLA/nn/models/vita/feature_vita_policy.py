"""A VITA action head on top of the decoder states of a frozen model."""

from __future__ import annotations

import torch

from Navik_VLA.nn.blocks.vita import (
    ActionEncoder,
    LatentFlow,
    SourceQFormer,
    TemporalActionDecoder,
    VelocityNetwork,
)
from Navik_VLA.nn.models.vita.vita_policy import VitaPolicy


class FeatureVitaPolicy(VitaPolicy):
    """:class:`VitaPolicy` whose observation is already encoded by another model.

    The decoder states of the image tokens take the place of the video transformer's keys and
    values, the states of the text tokens take the place of the instruction. Actions are scaled
    to about ``[-1, 1]`` inside the policy and returned in the dataset's units.

    Args:
        source, action_encoder, action_decoder, velocity, flow: as in :class:`VitaPolicy`.
        action_center, action_scale: per action value, ``[A]``.
    """

    def __init__(
        self,
        source: SourceQFormer,
        action_encoder: ActionEncoder,
        action_decoder: TemporalActionDecoder,
        velocity: VelocityNetwork,
        flow: LatentFlow,
        action_center: torch.Tensor,
        action_scale: torch.Tensor,
    ) -> None:
        super().__init__(
            torch.nn.Identity(),
            torch.nn.Identity(),
            source,
            action_encoder,
            action_decoder,
            velocity,
            flow,
        )
        self.register_buffer("action_center", action_center.clone())
        self.register_buffer("action_scale", action_scale.clone())

    def normalise(self, actions: torch.Tensor) -> torch.Tensor:
        """Dataset units -> the policy's range."""
        return (actions - self.action_center) / self.action_scale

    def encode_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decoder states -> ``z0 [B, Z]``."""
        memory = batch["memory"]  # [B, P, D]
        return self.source(
            memory, memory, batch["words"], batch["word_mask"], batch["state"]
        )  # [B, Z]

    @torch.no_grad()
    def predict_actions(self, batch: dict[str, torch.Tensor], steps: int = 1) -> torch.Tensor:
        """Actions ``[B, H, A]`` in dataset units."""
        was_training = self.training
        self.eval()
        try:
            chunk = self.generate(self.encode_features(batch), steps)  # [B, H, A]
        finally:
            self.train(was_training)
        return chunk * self.action_scale + self.action_center  # [B, H, A]

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """``batch`` (actions already normalised) -> ``(z0 [B, Z], z1 [B, Z])``."""
        z0 = self.encode_features(batch)  # [B, Z]
        z1 = self.action_encoder(batch["actions"], batch.get("action_is_pad"))  # [B, Z]
        return z0, z1
