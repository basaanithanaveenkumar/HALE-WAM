"""The policy: look once, build ``z0``, step to ``z1``, decode actions."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.nn.blocks.vita import (
    ActionEncoder,
    LatentFlow,
    SourceQFormer,
    TemporalActionDecoder,
    VelocityNetwork,
)


class VitaPolicy(nn.Module):
    """Connects the parts of the VITA action path.

    Args:
        vision: ``image, state -> (keys, values)``.
        text: ``instruction -> (tokens, mask)``.
        source: builds ``z0``.
        action_encoder: builds ``z1`` from demonstrated actions (training only).
        action_decoder: turns a latent back into actions.
        velocity: the action transformer.
        flow: path and sampler between ``z0`` and ``z1``.
    """

    def __init__(
        self,
        vision: nn.Module,
        text: nn.Module,
        source: SourceQFormer,
        action_encoder: ActionEncoder,
        action_decoder: TemporalActionDecoder,
        velocity: VelocityNetwork,
        flow: LatentFlow,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.text = text
        self.source = source
        self.action_encoder = action_encoder
        self.action_decoder = action_decoder
        self.velocity = velocity
        self.flow = flow

    def encode_observation(
        self, image: torch.Tensor, instruction: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        """``image [B, 3, H, W]``, ``instruction [B]``, ``state [B, S]`` -> ``z0 [B, Z]``."""
        keys, values = self.vision(image, state)  # [B, P, V] each
        tokens, mask = self.text(instruction)  # [B, L, T], [B, L]
        return self.source(keys, values, tokens, mask, state)  # [B, Z]

    def generate(self, source_latent: torch.Tensor, steps: int) -> torch.Tensor:
        """``z0 [B, Z]`` -> actions ``[B, H, A]`` through ``steps`` Euler steps and the decoder."""
        endpoint = self.flow.rollout(self.velocity, source_latent, steps)  # [B, Z]
        return self.action_decoder(endpoint)  # [B, H, A]

    @torch.no_grad()
    def predict(
        self, image: torch.Tensor, instruction: torch.Tensor, state: torch.Tensor, steps: int = 1
    ) -> torch.Tensor:
        """Actions ``[B, H, A]`` for an observation. The action encoder is not used."""
        was_training = self.training
        self.eval()
        try:
            return self.generate(self.encode_observation(image, instruction, state), steps)
        finally:
            self.train(was_training)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """``batch`` -> ``(z0 [B, Z], z1 [B, Z])`` for the training losses."""
        # 1. The start of the flow, from what is observed.
        z0 = self.encode_observation(batch["image"], batch["instruction"], batch["state"])  # [B, Z]
        # 2. Its end, from the demonstration.
        z1 = self.action_encoder(batch["actions"], batch.get("action_is_pad"))  # [B, Z]
        return z0, z1
