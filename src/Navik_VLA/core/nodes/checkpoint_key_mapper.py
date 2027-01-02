"""Maps legacy model ``state_dict`` keys to Section 9.3 sequential ``GraphModule`` keys."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch import Tensor

from Navik_VLA.core.errors.config_schema_error import ConfigSchemaError

_EXACT_RULES: dict[str, tuple[tuple[str, str], ...]] = {
    "vis_transformer": (
        ("pos_embed", "patch_pos.pos_embed"),
    ),
    "dit": (
        ("pos_embed", "patch_embed.pos_embed"),
    ),
    "rgb_frame_predictor": (
        ("world_action_tokens", "world_cond.world_action_tokens"),
        ("cfg_null_context", "world_cond.cfg_null_context"),
    ),
    "navik_vlm": (),
}

_PREFIX_RULES: dict[str, tuple[tuple[str, str], ...]] = {
    "vis_transformer": (
        ("patch_emb.", "patch_pos.patch_emb."),
        ("transformer.", "layers."),
        ("lay_norm.", "output_norm.norm."),
    ),
    "dit": (
        ("patch_embed.", "patch_embed.patch_embed."),
        ("time_embed.", "cond.time_embed."),
        ("interval_embed.", "cond.interval_embed."),
        ("context_embed.", "cond.context_embed."),
        ("context_gate.", "cond.context_gate."),
        ("blocks.", "blocks."),
        ("final_norm.", "head.final_norm."),
        ("unpatch_embed.", "head.unpatch_embed."),
    ),
    "rgb_frame_predictor": (
        ("text_action_cross_attn.", "world_cond.text_action_cross_attn."),
        ("dit_rgb.", "dit_rgb."),
        ("prior_head.", "prior_head."),
    ),
    "navik_vlm": (
        ("vit_vision_encoder.", "vision_encoder."),
        ("image_projector.", "image_projector."),
        ("state_encoder.", "state_encoder."),
        ("token_embedding.", "sequence_splice.token_embedding."),
        ("causal_decoder.", "causal_decoder."),
        ("lm_head.", "lm_head."),
        ("flow_matching_action_decoder.", "flow_action_decoder."),
        ("meanflow_visual_predictor.", "world_predictor."),
    ),
}


class CheckpointKeyMapper:
    """Bidirectional key mapper between legacy models and Section 9.3 sequential models.

    Supports exact key translation and checkpoint file conversion for all models
    migrated to Section 9.3 sequential YAML definitions:
    ``vis_transformer``, ``dit``, ``rgb_frame_predictor``, and ``navik_vlm``.
    """

    SUPPORTED_MODELS: tuple[str, ...] = (
        "vis_transformer",
        "dit",
        "rgb_frame_predictor",
        "navik_vlm",
    )

    @classmethod
    def _validate_model_kind(cls, model_kind: str) -> None:
        if model_kind not in cls.SUPPORTED_MODELS:
            raise ConfigSchemaError(
                f"Unsupported model_kind '{model_kind}'; expected one of {cls.SUPPORTED_MODELS}."
            )

    @classmethod
    def _translate_key(cls, model_kind: str, key: str, *, inverse: bool) -> str:
        exact_rules = _EXACT_RULES[model_kind]
        for legacy_key, seq_key in exact_rules:
            source = seq_key if inverse else legacy_key
            target = legacy_key if inverse else seq_key
            if key == source:
                return target

        prefix_rules = _PREFIX_RULES[model_kind]
        for legacy_prefix, seq_prefix in prefix_rules:
            source = seq_prefix if inverse else legacy_prefix
            target = legacy_prefix if inverse else seq_prefix
            if key.startswith(source):
                return f"{target}{key[len(source):]}"
        return key

    @classmethod
    def _translate_mapping(
        cls,
        model_kind: str,
        state_dict: Mapping[str, Tensor],
        *,
        inverse: bool,
    ) -> dict[str, Tensor]:
        cls._validate_model_kind(model_kind)
        mapped: dict[str, Tensor] = {}
        for key, value in state_dict.items():
            new_key = cls._translate_key(model_kind, key, inverse=inverse)
            if new_key in mapped:
                raise ConfigSchemaError(
                    f"Key collision while mapping '{model_kind}' key '{key}' -> '{new_key}'."
                )
            mapped[new_key] = value
        return mapped

    @classmethod
    def map_state_dict(
        cls,
        model_kind: str,
        legacy_sd: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """Map legacy model ``state_dict`` keys to Section 9.3 sequential ``GraphModule`` keys."""
        return cls._translate_mapping(model_kind, legacy_sd, inverse=False)

    @classmethod
    def unmap_state_dict(
        cls,
        model_kind: str,
        seq_sd: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """Map Section 9.3 sequential ``GraphModule`` keys back to exact legacy keys."""
        return cls._translate_mapping(model_kind, seq_sd, inverse=True)

    @classmethod
    def map_checkpoint_file(
        cls,
        model_kind: str,
        src_path: str | Path,
        dst_path: str | Path,
    ) -> Path:
        """Load a checkpoint file, map its ``state_dict`` keys, and save to ``dst_path``."""
        cls._validate_model_kind(model_kind)
        src = Path(src_path)
        dst = Path(dst_path)
        ckpt: Any = torch.load(src, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            updated = dict(ckpt)
            updated["model_state_dict"] = cls.map_state_dict(model_kind, ckpt["model_state_dict"])
            payload: Any = updated
        else:
            payload = cls.map_state_dict(model_kind, ckpt)
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, dst)
        logger.info("Mapped '{}' checkpoint keys: {} -> {}", model_kind, src, dst)
        return dst
