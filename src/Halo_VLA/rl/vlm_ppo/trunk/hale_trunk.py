"""HaloVLM used as a feature extractor: camera + state + instruction -> one vector."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.rl.vlm_ppo.config.trunk_config import TrunkConfig


class HaleTrunk(nn.Module):
    """The model's hidden state at ``<halo_action>``, joined with the normalised robot state.

    The DiT world model is switched off: acting does not use it.

    Args:
        config: size of the model.
        state_dim: width of the robot state.
        prompt: ``(input_ids [L], attention_mask [L])`` of the task, the same every step.
    """

    def __init__(
        self, config: TrunkConfig, state_dim: int, prompt: tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        super().__init__()
        self.model_config = HaloVLMConfig(
            img_size=config.img_size,
            patch_size=config.patch_size,
            emb_dim=config.emb_dim,
            vit_num_layers=config.num_layers,
            vit_num_heads=config.num_heads,
            vit_mlp_dim=config.emb_dim * 2,
            dec_num_layers=config.num_layers,
            dec_num_heads=config.num_heads,
            dec_mlp_dim=config.emb_dim * 2,
            state_dim=state_dim,
            state_hidden_dims=(config.emb_dim, config.emb_dim),
            enable_visual_dit=False,
            gradient_checkpointing=False,
        )
        self.vlm = HaloVLM(self.model_config)
        self.feature_dim = config.emb_dim + state_dim
        self.register_buffer("input_ids", prompt[0])
        self.register_buffer("attention_mask", prompt[1])
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        mean, std = self.model_config.img_mean, self.model_config.img_std
        self.register_buffer("image_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).view(1, 3, 1, 1))

    def set_state_statistics(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Mean and standard deviation ``[state_dim]`` of the demonstration states."""
        self.state_mean.copy_(mean)
        self.state_std.copy_(std)

    def forward(self, images: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """``images [B, H, W, 3]`` uint8, ``states [B, S]`` -> features ``[B, emb_dim + S]``."""
        batch = images.size(0)
        pixels = images.permute(0, 3, 1, 2).float() / 255.0  # [B, 3, H, W]
        pixels = (pixels - self.image_mean) / self.image_std  # [B, 3, H, W]
        state = (states - self.state_mean) / self.state_std  # [B, S]
        _, hidden, _, _ = self.vlm(
            images=pixels.unsqueeze(1),  # [B, 1, 3, H, W]
            input_ids=self.input_ids.expand(batch, -1),  # [B, L]
            attention_mask=self.attention_mask.expand(batch, -1),  # [B, L]
            states=state.unsqueeze(1),  # [B, 1, S]
        )
        return torch.cat([hidden[:, 0], state], dim=-1)  # [B, emb_dim + S]
