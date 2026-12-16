"""LiquidAI/LFM3-Omni-2B backbone for Halo-VLA, with optional pre-projector 3D lifting."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.config.tokens import sync_config_token_ids
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.models.llm_registry import LFM3_TARGETS
from Halo_VLA.nn.lifting import SpatialLifter

#: ImageNet normalisation used by HALE-WAM dataloaders vs LFM3-Omni's [-1, 1] normalisation.
DATASET_MEAN = (0.485, 0.456, 0.406)
DATASET_STD = (0.229, 0.224, 0.225)


class Lfm3OmniDecoder(nn.Module):
    """Any-to-any ``LiquidAI/LFM3-Omni-2B`` wrapper acting as vision + projector + causal decoder.

    By default (``omni_allow_lifting_before_projector=False`` or ``lifting_type="none"``),
    Omni uses its native ``vision_tower -> multi_modal_projector`` with **no lifting**.
    When ``omni_allow_lifting_before_projector=True`` and ``lifting_type != "none"``, a
    :class:`SpatialLifter` lifts the spatial features from ``vision_tower`` into 3D/BEV space
    **before** ``multi_modal_projector`` runs, and logs ``lifting/*`` TensorBoard metrics.
    """

    def __init__(self, config) -> None:
        super().__init__()
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_id = config.llm_model_id or "LiquidAI/LFM3-Omni-2B"
        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        dtype = dtype_map.get(config.llm_dtype, torch.bfloat16)

        logger.info("loading LFM3-Omni backbone {} (dtype={})", model_id, config.llm_dtype)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=dtype, trust_remote_code=True
        )

        # 1. Register universal VLA + discrete action tokens on the Omni tokenizer & resize embeddings.
        action_bins = int(getattr(config, "action_token_bins", 256))
        sync_config_token_ids(config, self.tokenizer, action_token_bins=action_bins)
        self.model.resize_token_embeddings(len(self.tokenizer))

        # 2. Configure fine-tuning (LoRA / frozen / full) while keeping multi_modal_projector trainable.
        self._configure_finetuning(config)

        # 3. Normalisation conversion from Dataset ImageNet stats -> Omni's [-1, 1] (mean=0.5, std=0.5).
        scale = torch.tensor(DATASET_STD, dtype=torch.float32) / 0.5
        shift = (torch.tensor(DATASET_MEAN, dtype=torch.float32) - 0.5) / 0.5
        self.register_buffer("scale", scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)

        v_cfg = self.model.config.vision_config
        self.patch_size = int(getattr(v_cfg, "patch_size", 16))
        self.merge_size = int(getattr(v_cfg, "spatial_merge_size", 2))
        self.temporal_patch_size = int(getattr(v_cfg, "temporal_patch_size", 2))
        self.downsample_factor = int(getattr(self.model.config, "downsample_factor", 2))
        self.img_size = int(getattr(config, "img_size", 224))
        self.vision_hidden_size = int(v_cfg.hidden_size)
        self.hidden_size = int(self.model.config.text_config.hidden_size)

        # 4. Bridges between HALE-WAM's emb_dim (state/action/world heads) and Omni's decoder width.
        self.to_llm = (
            nn.Linear(config.emb_dim, self.hidden_size)
            if self.hidden_size != config.emb_dim
            else nn.Identity()
        )
        self.from_llm = (
            nn.Linear(self.hidden_size, config.emb_dim)
            if self.hidden_size != config.emb_dim
            else nn.Identity()
        )
        for layer in (self.to_llm, self.from_llm):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        # 5. Optional lifting before Omni's multi_modal_projector.
        self.spatial_lifter: SpatialLifter | None = None
        self.share_image_features: bool = bool(getattr(config, "lifting_share_image_features", False))
        self.last_lifting_metrics: dict[str, torch.Tensor] = {}
        allow_lift = bool(getattr(config, "omni_allow_lifting_before_projector", False))
        lift_type = getattr(config, "lifting_type", "none")
        if lift_type != "none" and not allow_lift:
            logger.info(
                "Omni mode disables lifting by default (got lifting_type={!r}); "
                "set omni_allow_lifting_before_projector=true to lift before Omni projector.",
                lift_type,
            )
        elif lift_type != "none" and allow_lift:
            factor = self.patch_size * self.merge_size
            aligned_px = max(factor, ((config.img_size + factor - 1) // factor) * factor)
            grid_hw = aligned_px // self.patch_size
            self.spatial_lifter = SpatialLifter(
                lifting_type=lift_type,
                in_channels=self.vision_hidden_size,
                out_channels=self.vision_hidden_size,
                image_size=(aligned_px, aligned_px),
                feature_size=(grid_hw, grid_hw),
                num_cameras=getattr(config, "num_cameras", 1),
                lift_channels=getattr(config, "lifting_channels", 128),
                x_bounds=getattr(config, "lifting_x_bounds", (0.1, 1.3)),
                y_bounds=getattr(config, "lifting_y_bounds", (-0.6, 0.6)),
                z_bounds=getattr(config, "lifting_z_bounds", (-0.3, 0.7)),
                resolution=getattr(config, "lifting_resolution", (12, 12, 4)),
                num_layers=getattr(config, "lifting_num_layers", 2),
                num_heads=getattr(config, "lifting_num_heads", 4),
                depth_bins=getattr(config, "lifting_depth_bins", None),
                default_fov_deg=getattr(config, "lifting_default_fov_deg", 70.0),
            )
            logger.info("LFM3-Omni pre-projector lifting enabled: {}", lift_type)

    def _configure_finetuning(self, config) -> None:
        core = self.model.model
        finetune = getattr(config, "llm_finetune", "lora")
        # Always keep vision_tower frozen unless explicitly unfrozen; always keep multi_modal_projector trainable.
        if hasattr(core, "vision_tower"):
            core.vision_tower.requires_grad_(not config.resolved_vision_freeze)
        if finetune == "frozen":
            core.language_model.requires_grad_(False)
            self.model.lm_head.requires_grad_(False)
        elif finetune == "full":
            core.language_model.requires_grad_(True)
            self.model.lm_head.requires_grad_(True)
        else:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as exc:  # optional extra: pip install -e '.[finetune]'
                raise HaloVLAConfigError(
                    "LFM3-Omni LoRA needs peft; install the finetune extra or set llm_finetune: frozen"
                ) from exc

            from Halo_VLA.models.lora_targets import resolve_lora_target_modules

            raw_target = getattr(config, "llm_lora_target", None)
            if raw_target is None:
                raw_target = getattr(config, "llm_lora_target_modules", None)
            targets = resolve_lora_target_modules(
                raw_target,
                model=core.language_model,
                default_targets=LFM3_TARGETS,
            ) or list(LFM3_TARGETS)
            lora_cfg = LoraConfig(
                r=config.llm_lora_r,
                lora_alpha=config.llm_lora_alpha,
                lora_dropout=config.llm_lora_dropout,
                target_modules=targets,
                bias="none",
            )
            core.language_model = get_peft_model(core.language_model, lora_cfg)
            if getattr(config, "llm_lora_train_embeddings", True):
                core.language_model.get_input_embeddings().weight.requires_grad_(True)
                self.model.lm_head.weight.requires_grad_(True)
            else:
                self.model.lm_head.weight.requires_grad_(False)

        if hasattr(core, "multi_modal_projector"):
            core.multi_modal_projector.requires_grad_(True)

    @property
    def num_tokens_per_image(self) -> int:
        factor = self.patch_size * self.merge_size
        aligned = max(factor, ((self.img_size + factor - 1) // factor) * factor)
        gh = aligned // self.patch_size
        raw_count = (gh * gh) // (self.downsample_factor**2)
        if self.spatial_lifter is not None:
            x, y, _ = self.spatial_lifter.grid.resolution
            d = self.downsample_factor
            x_d = max(1, (x + d - 1) // d)
            y_d = max(1, (y + d - 1) // d)
            return x_d * y_d + (raw_count if self.share_image_features else 0)
        return raw_count

    def _patchify_images(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        """Convert ``[B, 3, H, W]`` into ``Lfm3VlVisionModel`` patches and ``grid_thw``."""
        x = images * self.scale + self.shift
        factor = self.patch_size * self.merge_size
        h, w = x.shape[-2:]
        rh = max(factor, ((h + factor - 1) // factor) * factor)
        rw = max(factor, ((w + factor - 1) // factor) * factor)
        if (rh, rw) != (h, w):
            x = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False)

        b, c, _, _ = x.shape
        gh, gw = rh // self.patch_size, rw // self.patch_size
        m, p, tp = self.merge_size, self.patch_size, self.temporal_patch_size
        patches = x.reshape(b, c, gh // m, m, p, gw // m, m, p)
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
        flat = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, tp, -1, -1)
            .reshape(b * gh * gw, c * tp * p * p)
        )
        grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long, device=x.device)
        return flat, grid_thw, gh, gw

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` (or ``[B, N_cam, 3, H, W]``) into ``[B, N_tok, hidden_size]``."""
        core = self.model.model
        if images.dim() == 4:
            images_cam = images.unsqueeze(1)
        else:
            images_cam = images
        b, n_cam, c, h, w = images_cam.shape

        flat_imgs = images_cam.reshape(b * n_cam, c, h, w)
        pixel_values, grid_thw, gh, gw = self._patchify_images(flat_imgs)
        vision_out = core.vision_tower(
            pixel_values.to(core.vision_tower.patchifier.weight.dtype),
            grid_thw=grid_thw,
            return_dict=True,
        )
        raw_tokens = vision_out.last_hidden_state  # [B*N_cam*gh*gw, 1024]

        if self.spatial_lifter is None:
            self.last_lifting_metrics = {}
            proj = core.multi_modal_projector(raw_tokens)  # [B*N_cam*toks, hidden_size]
            return proj.view(b, -1, self.hidden_size).float()

        # Pre-projector lifting (#18): un-merge patch order -> spatial [B, N_cam, 1024, gh, gw] -> lift -> re-pack -> projector.
        m = self.merge_size
        d = self.downsample_factor
        spatial = raw_tokens.float().view(b, n_cam, gh // m, gw // m, m, m, self.vision_hidden_size)
        spatial = spatial.permute(0, 1, 6, 2, 4, 3, 5).reshape(
            b, n_cam, self.vision_hidden_size, gh, gw
        )
        lift_out = self.spatial_lifter(spatial)
        self.last_lifting_metrics = lift_out.metrics

        bev = lift_out.bev_map  # [B, 1024, X, Y]
        bx, by = bev.shape[-2:]
        tx = max(d, ((bx + d - 1) // d) * d)
        ty = max(d, ((by + d - 1) // d) * d)
        if (tx, ty) != (bx, by):
            bev = F.interpolate(bev, size=(tx, ty), mode="bilinear", align_corners=False)

        # Group into d x d blocks to match Lfm3OmniMultiModalProjector's downsample reshape.
        grouped = bev.view(b, self.vision_hidden_size, tx // d, d, ty // d, d)
        grouped = grouped.permute(0, 2, 4, 3, 5, 1).reshape(
            -1, self.vision_hidden_size
        )
        proj_dtype = core.multi_modal_projector.linear_1.weight.dtype
        proj = core.multi_modal_projector(grouped.to(proj_dtype))
        lifted_proj = proj.view(b, (tx // d) * (ty // d), self.hidden_size).float()
        if not self.share_image_features:
            return lifted_proj
        raw_proj = core.multi_modal_projector(raw_tokens).view(b, -1, self.hidden_size).float()
        self.last_lifting_metrics["lifting/proj_2d_norm"] = raw_proj.detach().norm(dim=-1).mean()
        return torch.cat([lifted_proj, raw_proj], dim=1)

    def embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.model.language_model.get_input_embeddings()(input_ids)

    def project_in(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_llm(x)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        core = self.model.model
        lm_dtype = core.language_model.get_input_embeddings().weight.dtype
        out = core.language_model(
            inputs_embeds=inputs_embeds.to(lm_dtype),
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = out.last_hidden_state
        logits = self.model.lm_head(hidden.to(self.model.lm_head.weight.dtype)).float()
        mapped = self.from_llm(hidden.to(self.from_llm.weight.dtype) if isinstance(self.from_llm, nn.Linear) else hidden)
        return logits, mapped
