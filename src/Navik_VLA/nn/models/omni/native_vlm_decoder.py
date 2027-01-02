"""End-to-end Apache-2.0 native VLM wrapper (Qwen3.5, VisionPsy2, SmolVLM2) with no 3D lifting."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from loguru import logger

from Navik_VLA.core.config.tokens import sync_config_token_ids
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.llm_registry import register_hale_wam_llms
from Navik_VLA.nn.models.omni.native_vlm_finetune_configurator import NativeVLMFinetuneConfigurator
from Navik_VLA.nn.models.omni.native_vlm_image_patchifier import NativeVLMImagePatchifier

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
            raise NavikVLAConfigError("NativeVLMDecoder requires a tokenizer when hf_model is supplied")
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

        dims = NativeVLMFinetuneConfigurator.resolve_architecture_dims(
            self.model_type, v_cfg, self.model.config, self.img_size
        )
        self.patch_size = dims["patch_size"]
        self.merge_size = dims["merge_size"]
        self.temporal_patch_size = dims["temporal_patch_size"]
        self.v_img_size = dims["v_img_size"]
        self.scale_factor = dims["scale_factor"]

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
        raise NavikVLAConfigError("NativeVLMDecoder requires llm_backbone or llm_model_id")

    def _submodules(self) -> tuple[nn.Module, nn.Module, nn.Module, str]:
        """Return ``(vit_module, projector_module, text_decoder, text_attr_name)``."""
        core = self.model.model
        if self.model_type == "qwen3_5":
            return core.visual, core.visual.merger, core.language_model, "language_model"
        return core.vision_model, core.connector, core.text_model, "text_model"

    def _configure_finetuning(self, config, model_id: str) -> None:
        NativeVLMFinetuneConfigurator.configure(self, config, model_id)

    @property
    def num_tokens_per_image(self) -> int:
        return NativeVLMImagePatchifier.num_tokens_per_image(
            self.model_type,
            self.img_size,
            self.v_img_size,
            self.patch_size,
            self.merge_size,
            self.scale_factor,
        )

    def _patchify_qwen3_5(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert normalised ``[B, 3, H, W]`` into Qwen3.5 spatiotemporal patches and ``grid_thw``."""
        return NativeVLMImagePatchifier.patchify_qwen3_5(
            x, self.patch_size, self.merge_size, self.temporal_patch_size
        )

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` or ``[B, N_cam, 3, H, W]`` into ``[B, N_tok, hidden_size]``."""
        return NativeVLMImagePatchifier.encode_images(self, images)

    def _text_decoder(self) -> nn.Module:
        core = self.model.model
        return core.language_model if self.model_type == "qwen3_5" else core.text_model

    def embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``[B, L]`` -> ``[B, L, hidden_size]`` text embeddings."""
        return self._text_decoder().get_input_embeddings()(input_ids)  # [B, L, H]

    def parameter_breakdown(self) -> list[tuple[str, int, int]]:
        """Return non-overlapping ``(name, total, trainable)`` rows for vision, projector, and LLM."""
        return NativeVLMFinetuneConfigurator.parameter_breakdown(self)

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
