"""HaloVLM used as a feature extractor: camera + state + instruction -> one vector."""

from __future__ import annotations

import torch
from torch import nn

from Halo_VLA.config import HaloVLMConfig
from Halo_VLA.models.halo_vla import HaloVLM
from Halo_VLA.rl.config.trunk_config import TrunkConfig
from Halo_VLA.rl.policy.prompt_encoder import PromptEncoder


class HaleTrunk(nn.Module):
    """The model's hidden state at ``<halo_action>``, joined with the normalised robot state.

    Supports both lightweight pico trunks (default) and full tier ``HaloVLM`` configs when
    ``config.vla_config`` points to a Stage 2 mid-training YAML (e.g. ``configs/nano/midtrain.yaml``).
    The DiT world model is switched off: acting does not use it.

    Args:
        config: trunk size or ``vla_config`` reference.
        state_dim: width of the robot observation state.
        prompt: optional ``(input_ids [L], attention_mask [L])``; encoded automatically from
            ``instruction`` using the trunk's LLM/Omni tokenizer when ``None``.
        instruction: task text used when ``prompt`` is ``None``.
    """

    def __init__(
        self,
        config: TrunkConfig,
        state_dim: int,
        prompt: tuple[torch.Tensor, torch.Tensor] | None = None,
        instruction: str = "",
    ) -> None:
        super().__init__()
        self.model_config = self._build_model_config(config, state_dim)
        self.vlm = HaloVLM(self.model_config)
        self.feature_dim = self.model_config.emb_dim + state_dim
        if prompt is None:
            vlm_tok = getattr(getattr(self.vlm, "language", None), "tokenizer", None)
            tok_name = getattr(self.model_config, "llm_model_id", None) or config.tokenizer
            prompt = PromptEncoder(
                tok_name,
                self.model_config.img_size,
                vlm_tok,
                prompt_template=getattr(self.model_config, "prompt_template", "auto"),
                llm_backbone=getattr(self.model_config, "llm_backbone", None),
            ).encode(instruction, num_images=max(1, int(getattr(self.model_config, "num_cameras", 1))))
        self.register_buffer("input_ids", prompt[0])
        self.register_buffer("attention_mask", prompt[1])
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        mean, std = self.model_config.img_mean, self.model_config.img_std
        self.register_buffer("image_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("image_std", torch.tensor(std).view(1, 3, 1, 1))
        num_cams = max(1, int(getattr(self.model_config, "num_cameras", 1)))
        self.register_buffer("camera_intrinsics", torch.zeros(num_cams, 3, 3))
        self.register_buffer("camera_extrinsics", torch.zeros(num_cams, 4, 4))
        self.register_buffer("has_calibration", torch.tensor(False))

    @staticmethod
    def _build_model_config(config: TrunkConfig, state_dim: int) -> HaloVLMConfig:
        if config.vla_config:
            from Halo_VLA.training.model_factory import ModelFactory
            from Halo_VLA.training.train_arg_parser import parse_args

            args = parse_args(["--config", str(config.vla_config)])
            model_cfg = ModelFactory(args).config()
            model_cfg.enable_visual_dit = False
            model_cfg.gradient_checkpointing = False
            model_cfg.state_dim = state_dim
            return model_cfg
        return HaloVLMConfig(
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

    def set_state_statistics(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """Mean and standard deviation ``[state_dim]`` of the demonstration states."""
        self.state_mean.copy_(mean)
        self.state_std.copy_(std)

    def set_camera_calibration(
        self, intrinsics: torch.Tensor, cam_to_ego: torch.Tensor
    ) -> None:
        """Store ``intrinsics [N_cam, 3, 3]`` and ``cam_to_ego [N_cam, 4, 4]`` for 3D lifting."""
        num_cams = intrinsics.reshape(-1, 3, 3).size(0)
        self.camera_intrinsics.copy_(intrinsics.reshape(num_cams, 3, 3))
        self.camera_extrinsics.copy_(cam_to_ego.reshape(num_cams, 4, 4))
        self.has_calibration.fill_(True)

    def forward(self, images: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """``images [B, H, W, 3]`` or ``[B, N_cam, H, W, 3]`` uint8, ``states [B, S]`` -> ``[B, emb_dim + S]``."""
        batch = images.size(0)
        if images.dim() == 4:
            images = images.unsqueeze(1)  # [B, 1, H, W, 3]
        num_cams = images.size(1)
        pixels = images.permute(0, 1, 4, 2, 3).float() / 255.0  # [B, N_cam, 3, H, W]
        pixels = (pixels - self.image_mean.unsqueeze(1)) / self.image_std.unsqueeze(1)
        state = (states - self.state_mean) / self.state_std  # [B, S]
        calibration = None
        if bool(self.has_calibration.item()):
            calibration = {
                "intrinsics": self.camera_intrinsics[:num_cams].unsqueeze(0).expand(batch, -1, -1, -1),
                "cam_to_ego": self.camera_extrinsics[:num_cams].unsqueeze(0).expand(batch, -1, -1, -1),
            }
        _, hidden, _, _ = self.vlm(
            images=pixels,
            input_ids=self.input_ids.expand(batch, -1),  # [B, L]
            attention_mask=self.attention_mask.expand(batch, -1),  # [B, L]
            states=state.unsqueeze(1),  # [B, 1, S]
            calibration=calibration,
        )
        return torch.cat([hidden[:, 0].float(), state.float()], dim=-1)  # [B, emb_dim + S]
