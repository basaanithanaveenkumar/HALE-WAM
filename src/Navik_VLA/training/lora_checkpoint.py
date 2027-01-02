"""Separate LoRA adapter persistence and cross-stage merge-and-rewrap utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import nn


class LoRACheckpoint:
    """Manage saving, resuming, and cross-stage merging of PEFT LoRA adapters.

    Checkpoints (``navik_vla_best.pt``) store only base / non-LoRA weights with PEFT wrapper
    prefixes normalized, while LoRA adapters are stored separately in ``<ckpt_dir>/lora/``.
    """

    LORA_DIR_NAME = "lora"
    _LORA_KEY_TOKENS: tuple[str, ...] = (
        ".lora_A.",
        ".lora_B.",
        ".lora_embedding_A.",
        ".lora_embedding_B.",
        ".lora_magnitude_vector.",
    )

    @classmethod
    def is_lora_key(cls, key: str) -> bool:
        """Return ``True`` when ``key`` belongs to a LoRA adapter parameter."""
        return any(token in key for token in cls._LORA_KEY_TOKENS)

    @staticmethod
    def normalize_key(key: str) -> str:
        """Strip PEFT wrapper segments (``.base_model.model.``, ``.base_layer.``)."""
        return key.replace(".base_model.model.", ".").replace(".base_layer.", ".")

    @staticmethod
    def _unwrap_vla(model: nn.Module) -> nn.Module:
        """Unwrap ``DualSystemVLA`` if present, returning the inner ``NavikVLM``."""
        inner = getattr(model, "vla", None)
        if inner is not None:
            return inner
        return model

    @classmethod
    def _find_llm_slot(cls, model: nn.Module) -> tuple[nn.Module, str, nn.Module] | None:
        """Return ``(parent_module, attr_name, llm_module)`` for the LLM backbone if present."""
        root = cls._unwrap_vla(model)
        vlm = getattr(root, "vlm", None)
        if vlm is not None and hasattr(vlm, "_submodules"):
            _, _, text_dec, text_attr = vlm._submodules()
            parent = vlm.model.model
            return parent, text_attr, text_dec
        language = getattr(root, "language", None)
        if language is not None and hasattr(language, "model"):
            return language, "model", language.model
        return None

    @classmethod
    def find_peft_module(cls, model: nn.Module) -> tuple[nn.Module, str, nn.Module] | None:
        """Return ``(parent_module, attr_name, peft_model)`` if a PEFT LoRA wrapper is active."""
        slot = cls._find_llm_slot(model)
        if slot is None:
            return None
        parent, attr_name, llm_mod = slot
        if hasattr(llm_mod, "peft_config"):
            return parent, attr_name, llm_mod
        return None

    @classmethod
    def filter_base_state_dict(cls, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Drop all LoRA keys and normalize remaining PEFT wrapper key prefixes."""
        out: dict[str, torch.Tensor] = {}
        for key, tensor in state_dict.items():
            if cls.is_lora_key(key):
                continue
            norm_key = cls.normalize_key(key)
            if norm_key not in out:
                out[norm_key] = tensor
        return out

    @classmethod
    def extract_base_state_dict(cls, model: nn.Module) -> dict[str, torch.Tensor]:
        """Return ``model.state_dict()`` with LoRA keys stripped and wrapper prefixes normalized."""
        return cls.filter_base_state_dict(model.state_dict())

    @classmethod
    def save_adapter(cls, model: nn.Module, directory: str | Path) -> Path | None:
        """Save active PEFT LoRA adapters into ``<directory>/lora/``."""
        found = cls.find_peft_module(model)
        if found is None:
            return None
        _, _, peft_mod = found
        lora_dir = Path(directory) / cls.LORA_DIR_NAME
        lora_dir.mkdir(parents=True, exist_ok=True)
        peft_mod.save_pretrained(str(lora_dir))
        logger.info("Saved LoRA adapters -> {}", lora_dir)
        return lora_dir

    @classmethod
    def load_adapter_inplace(cls, model: nn.Module, ckpt_path: str | Path) -> bool:
        """Load LoRA adapter weights from ``<ckpt_dir>/lora/`` into an already-wrapped PEFT model."""
        lora_dir = Path(ckpt_path).parent / cls.LORA_DIR_NAME
        if not (lora_dir / "adapter_config.json").is_file():
            return False
        found = cls.find_peft_module(model)
        if found is None:
            return False
        from peft import load_peft_weights, set_peft_model_state_dict

        _, _, peft_mod = found
        weights = load_peft_weights(str(lora_dir))
        set_peft_model_state_dict(peft_mod, weights)
        logger.info("Loaded LoRA adapters from {}", lora_dir)
        return True

    @classmethod
    def unload_peft(cls, model: nn.Module) -> tuple[nn.Module, str, Any] | None:
        """Temporarily unwrap the active PEFT LoRA model, returning a handle for :meth:`rewrap_peft`."""
        found = cls.find_peft_module(model)
        if found is None:
            return None
        parent, attr_name, peft_mod = found
        stage_cfg = peft_mod.peft_config["default"]
        base_llm = peft_mod.unload()
        setattr(parent, attr_name, base_llm)
        return parent, attr_name, stage_cfg

    @classmethod
    def _merge_legacy_lora(
        cls,
        model: nn.Module,
        ckpt_path: str | Path,
        raw_state: dict[str, torch.Tensor],
        saved_config: Any | None,
    ) -> bool:
        """Merge embedded ``.lora_A.default.weight`` / ``.lora_B.default.weight`` pairs from a legacy ``.pt``."""
        pairs: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
        for key, tensor in raw_state.items():
            if ".lora_A.default.weight" in key:
                base_key = cls.normalize_key(key.replace(".lora_A.default.weight", ".weight"))
                # Deduplicate vlm./language. aliases referencing the same parameter.
                canon = base_key.replace("language.", "vlm.", 1) if base_key.startswith("language.") else base_key
                _, existing_b = pairs.get(canon, (None, None))
                pairs[canon] = (tensor, existing_b)
            elif ".lora_B.default.weight" in key:
                base_key = cls.normalize_key(key.replace(".lora_B.default.weight", ".weight"))
                canon = base_key.replace("language.", "vlm.", 1) if base_key.startswith("language.") else base_key
                existing_a, _ = pairs.get(canon, (None, None))
                pairs[canon] = (existing_a, tensor)

        if not pairs:
            return False

        params = dict(model.named_parameters())
        merged = 0
        for canon_key, (lora_a, lora_b) in pairs.items():
            if lora_a is None or lora_b is None:
                continue
            target_key = canon_key
            if target_key not in params:
                alt = canon_key.replace("vlm.", "language.", 1) if canon_key.startswith("vlm.") else canon_key
                if alt in params:
                    target_key = alt
                else:
                    continue
            param = params[target_key]
            r = int(lora_a.shape[0])
            alpha = float(getattr(saved_config, "llm_lora_alpha", 2 * r))
            scale = alpha / max(1, r)
            delta = scale * (lora_b.float() @ lora_a.float())
            if delta.shape != param.data.shape:
                continue
            with torch.no_grad():
                param.data.add_(delta.to(device=param.device, dtype=param.dtype))
            merged += 1

        if merged > 0:
            logger.info("Merged {} legacy LoRA layers from {} into base VLM", merged, ckpt_path)
            return True
        return False

    @classmethod
    def merge_previous_lora(
        cls,
        model: nn.Module,
        ckpt_path: str | Path,
        raw_state: dict[str, torch.Tensor],
        saved_config: Any | None,
    ) -> bool:
        """Merge previous-stage LoRA adapters into the unwrapped base LLM.

        Prefers ``<ckpt_dir>/lora/adapter_config.json`` via PEFT's ``merge_and_unload()``,
        and falls back to merging embedded legacy ``lora_A`` / ``lora_B`` tensors from ``raw_state``.
        """
        slot = cls._find_llm_slot(model)
        if slot is None:
            return False
        parent, attr_name, base_llm = slot
        lora_dir = Path(ckpt_path).parent / cls.LORA_DIR_NAME
        if (lora_dir / "adapter_config.json").is_file():
            from peft import PeftModel

            merged = PeftModel.from_pretrained(base_llm, str(lora_dir)).merge_and_unload()
            setattr(parent, attr_name, merged)
            logger.info("Merged previous-stage LoRA adapters from {} into base VLM", lora_dir)
            return True
        return cls._merge_legacy_lora(model, ckpt_path, raw_state, saved_config)

    @classmethod
    def rewrap_peft(
        cls,
        model: nn.Module,
        handle: tuple[nn.Module, str, Any],
        config: Any | None,
    ) -> None:
        """Re-apply the current stage's PEFT LoRA config onto the (now merged) base LLM."""
        from peft import get_peft_model

        parent, attr_name, stage_cfg = handle
        base_llm = getattr(parent, attr_name)
        wrapped = get_peft_model(base_llm, stage_cfg)
        setattr(parent, attr_name, wrapped)

        train_emb = bool(getattr(config, "llm_lora_train_embeddings", True))
        if hasattr(wrapped, "get_input_embeddings") and wrapped.get_input_embeddings() is not None:
            wrapped.get_input_embeddings().weight.requires_grad_(train_emb)
        root = cls._unwrap_vla(model)
        vlm = getattr(root, "vlm", None)
        if vlm is not None and hasattr(getattr(vlm, "model", None), "lm_head"):
            vlm.model.lm_head.weight.requires_grad_(train_emb)

        if getattr(config, "llm_gradient_checkpointing", False):
            base_dec = wrapped.get_base_model() if hasattr(wrapped, "get_base_model") else wrapped
            if hasattr(base_dec, "activation_checkpointing_enable"):
                base_dec.activation_checkpointing_enable()
            elif hasattr(base_dec, "gradient_checkpointing_enable"):
                base_dec.gradient_checkpointing_enable()
            if hasattr(base_dec, "enable_input_require_grads"):
                base_dec.enable_input_require_grads()
