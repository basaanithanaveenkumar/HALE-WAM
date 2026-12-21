"""End-to-end Apache-2.0 native VLM wrapper (Qwen3.5, VisionPsy2, SmolVLM2) with no 3D lifting."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from Halo_VLA.core.config.tokens import sync_config_token_ids
from Halo_VLA.core.exceptions import HaloVLAConfigError
from Halo_VLA.nn.models.llm_registry import LLAMA_MLP_TARGETS, register_hale_wam_llms
from Halo_VLA.nn.models.lora_targets import resolve_lora_target_modules

#: ImageNet normalisation used by HALE-WAM dataloaders vs [-1, 1] expected by Qwen3.5 & SmolVLM2.
DATASET_MEAN = (0.485, 0.456, 0.406)
DATASET_STD = (0.229, 0.224, 0.225)


class NativeVLMDecoder(nn.Module):
    """Wraps a native ``AutoModelForImageTextToText`` checkpoint as ViT + projector + causal decoder.

    Supports two Apache-2.0 architecture families with **no 3D lifting**:
    - ``qwen3_5`` (``Qwen/Qwen3.5-0.8B``, ``qvac/VisionPsy2-490M``)
    - ``smolvlm`` (``HuggingFaceTB/SmolVLM2-256M-Video-Instruct``)

    Provides independent trainability controls for the ViT encoder
    (``config.resolved_vision_freeze``) and the vision-to-LLM projector
    (``config.finetune_projector``), plus LoRA / full / frozen adaptation for the LLM.
    """

    def __init__(
        self,
        config,
        *,
        hf_model: nn.Module | None = None,
        tokenizer: Any = None,
    ) -> None:
        super().__init__()
        register_hale_wam_llms()
        model_id = self._resolve_model_id(config)
        dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        dtype = dtype_map.get(config.llm_dtype, torch.bfloat16)

        if hf_model is None:
            from transformers import AutoModelForImageTextToText, AutoTokenizer

            logger.info("loading native VLM backbone {} (dtype={})", model_id, config.llm_dtype)
            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_id)
            try:
                self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype)
            except TypeError:
                self.model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        else:
            self.model = hf_model
            self.tokenizer = tokenizer
        if self.tokenizer is None:
            raise HaloVLAConfigError("NativeVLMDecoder requires a tokenizer when hf_model is supplied")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 1. Register universal VLA + discrete action tokens before resizing / LoRA wrapping.
        action_bins = int(getattr(config, "action_token_bins", 256))
        sync_config_token_ids(config, self.tokenizer, action_token_bins=action_bins)
        from transformers.utils import logging as hf_logging

        prev_verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=True)
        finally:
            hf_logging.set_verbosity(prev_verbosity)

        # 2. Identify architecture family and native ViT / projector / LLM submodules.
        self.model_type = str(getattr(self.model.config, "model_type", ""))
        self.img_size = int(getattr(config, "img_size", 224))
        v_cfg = self.model.config.vision_config
        t_cfg = self.model.config.text_config
        self.vision_hidden_size = int(v_cfg.hidden_size)
        self.hidden_size = int(t_cfg.hidden_size)

        if self.model_type == "qwen3_5":
            self.patch_size = int(getattr(v_cfg, "patch_size", 16))
            self.merge_size = int(getattr(v_cfg, "spatial_merge_size", 2))
            self.temporal_patch_size = int(getattr(v_cfg, "temporal_patch_size", 2))
            self.v_img_size = self.img_size
            self.scale_factor = self.merge_size
        elif self.model_type == "smolvlm":
            self.patch_size = int(getattr(v_cfg, "patch_size", 16))
            self.merge_size = 1
            self.temporal_patch_size = 1
            self.v_img_size = int(getattr(v_cfg, "image_size", 512))
            self.scale_factor = int(getattr(self.model.config, "scale_factor", 4))
        else:
            raise HaloVLAConfigError(
                f"unsupported native VLM model_type {self.model_type!r}; expected 'qwen3_5' or 'smolvlm'"
            )

        # 3. Configure independent ViT, projector, and LLM finetuning flags.
        self._configure_finetuning(config, model_id)

        # 4. Normalisation conversion from Dataset ImageNet stats -> VLM's [-1, 1] range.
        scale = torch.tensor(DATASET_STD, dtype=torch.float32) / 0.5
        shift = (torch.tensor(DATASET_MEAN, dtype=torch.float32) - 0.5) / 0.5
        self.register_buffer("scale", scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)

        # 5. Bridges between HALE-WAM's emb_dim (state/action/world heads) and VLM decoder width.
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

        self.last_lifting_metrics: dict[str, torch.Tensor] = {}

    @staticmethod
    def _resolve_model_id(config) -> str:
        if getattr(config, "llm_model_id", None):
            return str(config.llm_model_id)
        if getattr(config, "llm_backbone", None):
            from hale_core.nn.llm.registry import get_llm_backbone_spec

            return get_llm_backbone_spec(str(config.llm_backbone)).model_id
        raise HaloVLAConfigError("NativeVLMDecoder requires llm_backbone or llm_model_id")

    def _submodules(self) -> tuple[nn.Module, nn.Module, nn.Module, str]:
        """Return ``(vit_module, projector_module, text_decoder, text_attr_name)``."""
        core = self.model.model
        if self.model_type == "qwen3_5":
            return core.visual, core.visual.merger, core.language_model, "language_model"
        return core.vision_model, core.connector, core.text_model, "text_model"

    def _configure_finetuning(self, config, model_id: str) -> None:
        from hale_core.nn.llm.spec import QWEN3_5_TARGETS

        core = self.model.model
        vit, projector, text_decoder, text_attr = self._submodules()
        finetune_vision = not bool(config.resolved_vision_freeze)
        finetune_projector = bool(getattr(config, "finetune_projector", True))

        # Order matters for Qwen3.5 where `merger` is a child of `core.visual`.
        vit.requires_grad_(finetune_vision)
        projector.requires_grad_(finetune_projector)

        finetune = getattr(config, "llm_finetune", "lora")
        if finetune == "frozen":
            text_decoder.requires_grad_(False)
            self.model.lm_head.requires_grad_(False)
        elif finetune == "full":
            text_decoder.requires_grad_(True)
            self.model.lm_head.requires_grad_(True)
        else:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as exc:
                raise HaloVLAConfigError(
                    "Native VLM LoRA needs peft; install the finetune extra or set llm_finetune: frozen"
                ) from exc
            defaults = QWEN3_5_TARGETS if self.model_type == "qwen3_5" else LLAMA_MLP_TARGETS
            raw_target = getattr(config, "llm_lora_target", None)
            if raw_target is None:
                raw_target = getattr(config, "llm_lora_target_modules", None)
            targets = resolve_lora_target_modules(
                raw_target,
                model=text_decoder,
                default_targets=defaults,
            ) or list(defaults)
            lora_cfg = LoraConfig(
                r=config.llm_lora_r,
                lora_alpha=config.llm_lora_alpha,
                lora_dropout=config.llm_lora_dropout,
                target_modules=targets,
                bias="none",
            )
            wrapped = get_peft_model(text_decoder, lora_cfg)
            setattr(core, text_attr, wrapped)
            text_decoder = wrapped
            train_emb = bool(getattr(config, "llm_lora_train_embeddings", True))
            text_decoder.get_input_embeddings().weight.requires_grad_(train_emb)
            self.model.lm_head.weight.requires_grad_(train_emb)

        if getattr(config, "llm_gradient_checkpointing", False):
            base_dec = (
                text_decoder.get_base_model() if hasattr(text_decoder, "get_base_model") else text_decoder
            )
            if hasattr(base_dec, "activation_checkpointing_enable"):
                base_dec.activation_checkpointing_enable()
            elif hasattr(base_dec, "gradient_checkpointing_enable"):
                base_dec.gradient_checkpointing_enable()
            if hasattr(base_dec, "enable_input_require_grads"):
                base_dec.enable_input_require_grads()

        logger.info(
            "NativeVLM {} ({}) | ViT={} | Projector={} | LLM={}",
            model_id,
            self.model_type,
            "trainable" if finetune_vision else "frozen",
            "trainable" if finetune_projector else "frozen",
            finetune,
        )

    @property
    def num_tokens_per_image(self) -> int:
        if self.model_type == "qwen3_5":
            factor = self.patch_size * self.merge_size
            aligned = max(factor, ((self.img_size + factor - 1) // factor) * factor)
            gh = aligned // self.patch_size
            return (gh // self.merge_size) ** 2
        return ((self.v_img_size // self.patch_size) // self.scale_factor) ** 2

    def _patchify_qwen3_5(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert normalised ``[B, 3, H, W]`` into Qwen3.5 spatiotemporal patches and ``grid_thw``."""
        factor = self.patch_size * self.merge_size
        h, w = x.shape[-2:]
        rh = max(factor, ((h + factor - 1) // factor) * factor)
        rw = max(factor, ((w + factor - 1) // factor) * factor)
        if (rh, rw) != (h, w):
            x = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False)  # [B, 3, rh, rw]
        b, c, _, _ = x.shape
        gh, gw = rh // self.patch_size, rw // self.patch_size
        m, p, tp = self.merge_size, self.patch_size, self.temporal_patch_size
        patches = x.reshape(b, c, gh // m, m, p, gw // m, m, p)  # [B, C, gh/m, m, p, gw/m, m, p]
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)  # [B, gh/m, gw/m, m, m, C, p, p]
        flat = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, tp, -1, -1)
            .reshape(b * gh * gw, c * tp * p * p)
        )  # [B*gh*gw, C*tp*p*p]
        grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long, device=x.device)  # [B, 3]
        return flat, grid_thw

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` or ``[B, N_cam, 3, H, W]`` into ``[B, N_tok, hidden_size]``."""
        vit, _, _, _ = self._submodules()
        vit_dtype = next(vit.parameters()).dtype
        if images.dim() == 4:
            images_cam = images.unsqueeze(1)  # [B, 1, 3, H, W]
        else:
            images_cam = images  # [B, N_cam, 3, H, W]
        b, n_cam, c, h, w = images_cam.shape
        flat_imgs = images_cam.reshape(b * n_cam, c, h, w)  # [B*N_cam, 3, H, W]
        norm_imgs = (flat_imgs * self.scale + self.shift).to(vit_dtype)  # [B*N_cam, 3, H, W]

        if self.model_type == "qwen3_5":
            flat_patches, grid_thw = self._patchify_qwen3_5(norm_imgs)
            out = self.model.get_image_features(flat_patches, grid_thw)
        else:
            resized = F.interpolate(
                norm_imgs,
                size=(self.v_img_size, self.v_img_size),
                mode="bilinear",
                align_corners=False,
            )  # [B*N_cam, 3, S, S]
            out = self.model.get_image_features(resized.unsqueeze(1))

        feats = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out
        if isinstance(feats, (tuple, list)):
            feats = torch.cat([t.reshape(-1, self.hidden_size) for t in feats], dim=0)  # [B*N_cam*P, H]
        self.last_lifting_metrics = {}
        return feats.reshape(b, -1, self.hidden_size).float()  # [B, N_cam*P, H]

    def _text_decoder(self) -> nn.Module:
        core = self.model.model
        return core.language_model if self.model_type == "qwen3_5" else core.text_model

    def embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``[B, L]`` -> ``[B, L, hidden_size]`` text embeddings."""
        return self._text_decoder().get_input_embeddings()(input_ids)  # [B, L, H]

    def parameter_breakdown(self) -> list[tuple[str, int, int]]:
        """Return non-overlapping ``(name, total, trainable)`` rows for vision, projector, and LLM."""
        vit, projector, _, _ = self._submodules()

        def _count_unique(modules: list[nn.Module], seen: set[int]) -> tuple[int, int]:
            total = 0
            trainable = 0
            for mod in modules:
                for p in mod.parameters():
                    pid = id(p)
                    if pid in seen:
                        continue
                    seen.add(pid)
                    n = p.numel()
                    total += n
                    if p.requires_grad:
                        trainable += n
            return total, trainable

        seen: set[int] = set()
        # Count projector first so Qwen3.5's nested `visual.merger` is not double-counted under ViT.
        proj_total, proj_train = _count_unique([projector, self.to_llm, self.from_llm], seen)
        vit_total, vit_train = _count_unique([vit], seen)
        llm_total, llm_train = _count_unique([self], seen)

        rows = [("vlm.vision_encoder", vit_total, vit_train)]
        if proj_total > 0:
            rows.append(("vlm.projector", proj_total, proj_train))
        rows.append(("vlm.llm_backbone", llm_total, llm_train))
        return rows

    def project_in(self, x: torch.Tensor) -> torch.Tensor:
        """``[..., emb_dim]`` -> ``[..., hidden_size]`` bridge into the VLM decoder."""
        inp = x.to(self.to_llm.weight.dtype) if isinstance(self.to_llm, nn.Linear) else x
        return self.to_llm(inp)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the VLM text decoder over ``inputs_embeds [B, T, H]`` -> ``(logits, emb_hidden)``."""
        dec = self._text_decoder()
        lm_dtype = dec.get_input_embeddings().weight.dtype
        out = dec(
            inputs_embeds=inputs_embeds.to(lm_dtype),  # [B, T, H]
            attention_mask=attention_mask,  # [B, T]
            use_cache=False,
            return_dict=True,
        )
        hidden = out.last_hidden_state  # [B, T, H]
        logits = self.model.lm_head(hidden.to(self.model.lm_head.weight.dtype)).float()  # [B, T, V]
        mapped_in = hidden.to(self.from_llm.weight.dtype) if isinstance(self.from_llm, nn.Linear) else hidden
        mapped = self.from_llm(mapped_in)  # [B, T, emb_dim]
        return logits, mapped
