"""NavikVLM used as a feature extractor: camera + state + instruction -> one vector."""

from __future__ import annotations

import torch
from torch import nn

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.nn.models.navik_vla import NavikVLM
from Navik_VLA.rl.config.trunk_config import TrunkConfig
from Navik_VLA.rl.policy.prompt_encoder import PromptEncoder


class HaleTrunk(nn.Module):
    """The model's hidden state at ``<halo_action>``, joined with the normalised robot state.

    Supports both lightweight pico trunks (default) and full tier ``NavikVLM`` configs when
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
        vlm: NavikVLM | None = None,
    ) -> None:
        super().__init__()
        if vlm is not None:
            self.vlm = vlm
            self.model_config = vlm.config
        else:
            self.model_config = self._build_model_config(config, state_dim)
            self.vlm = NavikVLM(self.model_config)
        self.feature_dim = self.model_config.emb_dim + state_dim
        self.num_sample_frames = self._resolve_num_sample_frames(config)
        self.num_predict_frames = self._resolve_num_predict_frames(config)
        if prompt is None:
            self.num_states = self._resolve_num_state_frames(config, self.num_sample_frames)
            vlm_tok = getattr(getattr(self.vlm, "language", None), "tokenizer", None)
            tok_name = getattr(self.model_config, "llm_model_id", None) or config.tokenizer
            num_cams = max(1, int(getattr(self.model_config, "num_cameras", 1)))
            cameras = ("overhead_cam", "wrist_cam_left", "wrist_cam_right")[:num_cams] if num_cams > 1 else None
            prompt_style = "droid"
            system_prompt = None
            if config.vla_config:
                from Navik_VLA.core.config.run_config import load_vla_config

                vla_cfg = load_vla_config(config.vla_config)
                if getattr(vla_cfg.data, "dataset", "") == "simulation_bc":
                    prompt_style = "simulation_bc"
                system_prompt = getattr(vla_cfg.data, "system_prompt", None)
            prompt = PromptEncoder(
                tok_name,
                self.model_config.img_size,
                vlm_tok,
                prompt_template=getattr(self.model_config, "prompt_template", "auto"),
                llm_backbone=getattr(self.model_config, "llm_backbone", None),
                num_predict_frames=self.num_predict_frames,
                num_world_tokens_per_frame=max(1, int(getattr(self.model_config, "num_world_tokens_per_frame", 1))),
                num_action_query_tokens=max(1, int(getattr(self.model_config, "num_action_query_tokens", 1))),
            ).encode(
                instruction,
                num_images=num_cams * self.num_sample_frames,
                num_states=self.num_states,
                cameras=cameras,
                prompt_style=prompt_style,
                system_prompt=system_prompt,
            )
        else:
            state_tok_id = getattr(self.model_config, "state_token_id", None)
            count = int((prompt[0] == state_tok_id).sum().item()) if state_tok_id is not None else 1
            self.num_states = max(1, count)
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
    def _resolve_num_sample_frames(config: TrunkConfig) -> int:
        if config.vla_config:
            from Navik_VLA.core.config.run_config import load_vla_config

            vla_cfg = load_vla_config(config.vla_config)
            return max(1, int(getattr(vla_cfg.data.moma, "num_frames", 1)))
        return 1

    @staticmethod
    def _resolve_num_state_frames(config: TrunkConfig, num_sample_frames: int) -> int:
        if config.vla_config:
            from Navik_VLA.core.config.run_config import load_vla_config

            vla_cfg = load_vla_config(config.vla_config)
            hist_s = getattr(vla_cfg.data, "history_horizon_seconds", None)
            if hist_s is not None and float(hist_s) > 0:
                return max(1, num_sample_frames)
        return 1

    @staticmethod
    def _resolve_num_predict_frames(config: TrunkConfig) -> int:
        if config.use_world_tokens and config.vla_config:
            from Navik_VLA.core.config.run_config import load_vla_config

            vla_cfg = load_vla_config(config.vla_config)
            wm = getattr(vla_cfg.model, "world_model", None)
            n = getattr(wm, "num_predict_frames", None) if wm is not None else None
            if n is None:
                n = vla_cfg.train_arguments().get("num_predict_frames")
            if n is None:
                n = getattr(vla_cfg.data.moma, "num_predict_frames", 0)
            return max(0, int(n or 0))
        return 0

    @staticmethod
    def _build_model_config(config: TrunkConfig, state_dim: int) -> NavikVLMConfig:
        if config.vla_config:
            from Navik_VLA.training.model_factory import ModelFactory
            from Navik_VLA.training.train_arg_parser import parse_args

            args = parse_args(["--config", str(config.vla_config)])
            model_cfg = ModelFactory(args).config()
            from Navik_VLA.core.config.run_config import load_vla_config

            vla_cfg = load_vla_config(config.vla_config)
            wm_cfg = getattr(vla_cfg.model, "world_model", None)
            if wm_cfg is not None:
                model_cfg.num_world_tokens_per_frame = max(1, int(getattr(wm_cfg, "num_world_tokens_per_frame", 1)))
            act_cfg = getattr(vla_cfg.model, "action", None)
            if act_cfg is not None:
                model_cfg.num_action_query_tokens = max(1, int(getattr(act_cfg, "num_action_query_tokens", 1)))
            model_cfg.enable_visual_dit = bool(model_cfg.enable_visual_dit and config.use_world_model)
            model_cfg.gradient_checkpointing = False
            if config.llm_lora_r is not None:
                model_cfg.llm_lora_r = config.llm_lora_r
            if config.llm_lora_alpha is not None:
                model_cfg.llm_lora_alpha = config.llm_lora_alpha
            if model_cfg.state_dim < state_dim:
                model_cfg.state_dim = state_dim
            return model_cfg
        return NavikVLMConfig(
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
        """``images [B, H, W, 3]`` or ``[B, N_img, H, W, 3]`` uint8, ``states [B, S]`` or ``[B, N_state, S]`` -> ``[B, emb_dim + S]``."""
        batch = images.size(0)
        if images.dim() == 4:
            images = images.unsqueeze(1)  # [B, 1, H, W, 3]
        num_images = images.size(1)
        pixels = images.permute(0, 1, 4, 2, 3).float() / 255.0  # [B, N_img, 3, H, W]
        pixels = (pixels - self.image_mean.unsqueeze(1)) / self.image_std.unsqueeze(1)  # [B, N_img, 3, H, W]
        norm_states = (states - self.state_mean) / self.state_std  # [B, S] or [B, T_s, S]
        if norm_states.dim() == 2:
            curr_state = norm_states  # [B, S]
            vlm_states = norm_states.unsqueeze(1).expand(-1, self.num_states, -1)  # [B, N_state, S]
        else:
            curr_state = norm_states[:, -1]  # [B, S]
            t_s = norm_states.size(1)
            if t_s == self.num_states:
                vlm_states = norm_states  # [B, N_state, S]
            elif t_s > self.num_states:
                vlm_states = norm_states[:, -self.num_states :]  # [B, N_state, S]
            else:
                pad = norm_states[:, :1].expand(-1, self.num_states - t_s, -1)  # [B, N_state - T_s, S]
                vlm_states = torch.cat([pad, norm_states], dim=1)  # [B, N_state, S]
        calibration = None
        if bool(self.has_calibration.item()):
            n_cam = self.camera_intrinsics.size(0)
            if num_images > n_cam and num_images % n_cam == 0:
                frames_per_cam = num_images // n_cam
                intr = self.camera_intrinsics.repeat_interleave(frames_per_cam, dim=0)
                extr = self.camera_extrinsics.repeat_interleave(frames_per_cam, dim=0)
            else:
                intr = self.camera_intrinsics[:num_images]
                extr = self.camera_extrinsics[:num_images]
            calibration = {
                "intrinsics": intr.unsqueeze(0).expand(batch, -1, -1, -1),
                "cam_to_ego": extr.unsqueeze(0).expand(batch, -1, -1, -1),
            }
        if self.model_config.state_dim > vlm_states.size(-1):
            from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots

            is_panda = vlm_states.size(-1) in (16, 33)
            embodiment = "bimanual_panda" if is_panda else "aloha"
            start, stop = EmbodimentSlots.slice_for(embodiment, int(self.model_config.state_dim))
            packed = torch.zeros(
                vlm_states.size(0),
                vlm_states.size(1),
                int(self.model_config.state_dim),
                device=vlm_states.device,
                dtype=vlm_states.dtype,
            )
            if vlm_states.size(-1) == 27 and (stop - start) == 14:
                # Map LiftTask/TransferTask 27-D [q_left(6), q_right(6), ctrl_left(7), ctrl_right(7), t(1)]
                # into SimulationBCDataset's 14-D [q_left(6), g_left(1), q_right(6), g_right(1)] layout.
                aloha_14 = torch.cat(
                    [
                        vlm_states[:, :, 0:6],
                        vlm_states[:, :, 18:19],
                        vlm_states[:, :, 6:12],
                        vlm_states[:, :, 25:26],
                    ],
                    dim=-1,
                )
                packed[:, :, start:stop] = aloha_14
            else:
                width = min(stop - start, vlm_states.size(-1))
                packed[:, :, start : start + width] = vlm_states[:, :, :width]
            vlm_states = packed
        amp_device = pixels.device.type
        if amp_device in ("cuda", "mps"):
            amp_dtype = (
                torch.bfloat16
                if (amp_device == "mps" or torch.cuda.is_bf16_supported())
                else torch.float16
            )
            with torch.autocast(device_type=amp_device, dtype=amp_dtype):
                _, hidden, _, _ = self.vlm(
                    images=pixels,
                    input_ids=self.input_ids.expand(batch, -1),  # [B, L]
                    attention_mask=self.attention_mask.expand(batch, -1),  # [B, L]
                    states=vlm_states,  # [B, N_state, S]
                    calibration=calibration,
                )
        else:
            _, hidden, _, _ = self.vlm(
                images=pixels,
                input_ids=self.input_ids.expand(batch, -1),  # [B, L]
                attention_mask=self.attention_mask.expand(batch, -1),  # [B, L]
                states=vlm_states,  # [B, N_state, S]
                calibration=calibration,
            )
        if hidden is None:
            raise ValueError(
                "HaleTrunk received no <halo_action> hidden states; ensure prompt includes <halo_action>."
            )
        if hidden.size(1) > 1:
            action_emb = hidden.mean(dim=1)  # [B, emb_dim] pool query tokens (preserves Critic feature_dim)
        else:
            action_emb = hidden[:, 0]  # [B, emb_dim]
        return torch.cat([action_emb.float(), curr_state.float()], dim=-1)  # [B, emb_dim + S]
