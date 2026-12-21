"""Applies LoRA fine-tuning to all pretrained non-LLM modules during midtrain and RL."""

from __future__ import annotations

import torch.nn as nn
from loguru import logger

from Halo_VLA.models.halo_vla.lora_linear import LoRALinear


class PretrainedLoRAAdapter:
    """Freezes pretrained HaloVLM modules and attaches trainable LoRA adapters to their linear layers."""

    PRETRAINED_MODULES = (
        "spatial_lifter",
        "triplane_projectors",
        "image_projector",
        "raw_image_projector",
        "state_encoder",
        "flow_matching_action_decoder",
        "meanflow_visual_predictor",
    )

    @classmethod
    def _wrap_linear_children(
        cls, module: nn.Module, r: int, alpha: int, dropout: float
    ) -> int:
        wrapped = 0
        for name, child in list(module.named_children()):
            # Skip nn.MultiheadAttention.out_proj because F.multi_head_attention_forward reads .weight directly.
            if isinstance(module, nn.MultiheadAttention) and name == "out_proj":
                continue
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                wrapped += 1
            else:
                wrapped += cls._wrap_linear_children(child, r=r, alpha=alpha, dropout=dropout)
        return wrapped

    @classmethod
    def apply(
        cls,
        model: nn.Module,
        *,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ) -> int:
        """Freeze base weights of pretrained modules and wrap their ``nn.Linear`` layers with LoRA."""
        finetune_proj = bool(getattr(getattr(model, "config", None), "finetune_projector", True))
        projector_modules = {"triplane_projectors", "image_projector", "raw_image_projector"}
        total_wrapped = 0
        for attr in cls.PRETRAINED_MODULES:
            mod = getattr(model, attr, None)
            if mod is None:
                continue
            for param in mod.parameters():
                param.requires_grad_(False)
            if attr in projector_modules and not finetune_proj:
                continue
            total_wrapped += cls._wrap_linear_children(mod, r=r, alpha=alpha, dropout=dropout)
        for emb_name in ("plane_type_embeddings", "raw_image_type_embedding"):
            emb = getattr(model, emb_name, None)
            if isinstance(emb, nn.ParameterDict):
                for p in emb.values():
                    p.requires_grad_(False)
            elif isinstance(emb, nn.Parameter):
                emb.requires_grad_(False)
        logger.info("PretrainedLoRAAdapter: wrapped {} linear layers (r={}, alpha={})", total_wrapped, r, alpha)
        return total_wrapped
