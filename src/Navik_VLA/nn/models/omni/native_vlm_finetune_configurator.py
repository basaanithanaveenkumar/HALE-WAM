"""Finetuning setup and parameter accounting for ``NativeVLMDecoder``."""

from __future__ import annotations

import torch
import torch.nn as nn
from loguru import logger

from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.llm_registry import LLAMA_MLP_TARGETS
from Navik_VLA.nn.models.lora_targets import resolve_lora_target_modules
from Navik_VLA.nn.models.molora_adapter import MoLoRAAdapter


class NativeVLMFinetuneConfigurator:
    """Applies ViT/projector/LLM finetuning policies and computes unique parameter counts."""

    @staticmethod
    def resolve_architecture_dims(model_type: str, v_cfg, model_cfg, img_size: int) -> dict[str, int]:
        """Resolve patch/merge/scale dimensions for supported native VLM families."""
        if model_type == "qwen3_5":
            merge_size = int(getattr(v_cfg, "spatial_merge_size", 2))
            return {
                "patch_size": int(getattr(v_cfg, "patch_size", 16)),
                "merge_size": merge_size,
                "temporal_patch_size": int(getattr(v_cfg, "temporal_patch_size", 2)),
                "v_img_size": img_size,
                "scale_factor": merge_size,
            }
        if model_type == "smolvlm":
            return {
                "patch_size": int(getattr(v_cfg, "patch_size", 16)),
                "merge_size": 1,
                "temporal_patch_size": 1,
                "v_img_size": int(getattr(v_cfg, "image_size", 512)),
                "scale_factor": int(getattr(model_cfg, "scale_factor", 4)),
            }
        raise NavikVLAConfigError(
            f"unsupported native VLM model_type {model_type!r}; expected 'qwen3_5' or 'smolvlm'"
        )

    @staticmethod
    def configure(decoder, config, model_id: str) -> None:
        """Apply independent ViT, projector, LLM (frozen/full/LoRA), and checkpointing flags."""
        from hale_core.nn.llm.spec import QWEN3_5_TARGETS

        core = decoder.model.model
        vit, projector, text_decoder, text_attr = decoder._submodules()
        finetune_vision = not bool(config.resolved_vision_freeze)
        finetune_projector = bool(getattr(config, "finetune_projector", True))

        # Order matters for Qwen3.5 where `merger` is nested inside `core.visual`.
        vit.requires_grad_(finetune_vision)
        projector.requires_grad_(finetune_projector)

        finetune = getattr(config, "llm_finetune", "lora")
        if finetune == "frozen":
            text_decoder.requires_grad_(False)
            decoder.model.lm_head.requires_grad_(False)
        elif finetune == "full":
            text_decoder.requires_grad_(True)
            decoder.model.lm_head.requires_grad_(True)
        elif bool(getattr(config, "llm_molora_enabled", False)):
            targets = NativeVLMFinetuneConfigurator._resolve_targets(decoder, text_decoder, config)
            MoLoRAAdapter.apply(
                text_decoder,
                target_modules=targets,
                num_experts=int(getattr(config, "llm_molora_num_experts", 4)),
                r=int(config.llm_lora_r),
                top_k=int(getattr(config, "llm_molora_top_k", 2)),
                alpha=int(config.llm_lora_alpha),
                dropout=float(config.llm_lora_dropout),
                routing=str(getattr(config, "llm_molora_routing", "top_k")),
                router_temp=float(getattr(config, "llm_molora_router_temp", 1.0)),
                router_noise=float(getattr(config, "llm_molora_router_noise", 0.0)),
            )
            train_emb = bool(getattr(config, "llm_lora_train_embeddings", True))
            text_decoder.get_input_embeddings().weight.requires_grad_(train_emb)
            decoder.model.lm_head.weight.requires_grad_(train_emb)
        else:
            try:
                from peft import LoraConfig, get_peft_model
            except ImportError as exc:
                raise NavikVLAConfigError(
                    "Native VLM LoRA needs peft; install the finetune extra or set llm_finetune: frozen"
                ) from exc
            targets = NativeVLMFinetuneConfigurator._resolve_targets(decoder, text_decoder, config)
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
            decoder.model.lm_head.weight.requires_grad_(train_emb)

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
            decoder.model_type,
            "trainable" if finetune_vision else "frozen",
            "trainable" if finetune_projector else "frozen",
            finetune,
        )

    @staticmethod
    def _resolve_targets(decoder, text_decoder, config) -> list[str]:
        """Resolve configured or default LoRA/MoLoRA target module names."""
        from hale_core.nn.llm.spec import QWEN3_5_TARGETS

        defaults = QWEN3_5_TARGETS if decoder.model_type == "qwen3_5" else LLAMA_MLP_TARGETS
        raw_target = getattr(config, "llm_lora_target", None) or getattr(
            config, "llm_lora_target_modules", None
        )
        return resolve_lora_target_modules(
            raw_target, model=text_decoder, default_targets=defaults
        ) or list(defaults)

    @staticmethod
    def parameter_breakdown(decoder) -> list[tuple[str, int, int]]:
        """Return non-overlapping ``(name, total, trainable)`` rows for vision, projector, and LLM."""
        vit, projector, _, _ = decoder._submodules()

        def _count_unique(modules: list[nn.Module], seen: set[int]) -> tuple[int, int]:
            total, trainable = 0, 0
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
        proj_total, proj_train = _count_unique([projector, decoder.to_llm, decoder.from_llm], seen)
        vit_total, vit_train = _count_unique([vit], seen)
        llm_total, llm_train = _count_unique([decoder], seen)
        rows = [("vlm.vision_encoder", vit_total, vit_train)]
        if proj_total > 0:
            rows.append(("vlm.projector", proj_total, proj_train))
        rows.append(("vlm.llm_backbone", llm_total, llm_train))
        return rows
