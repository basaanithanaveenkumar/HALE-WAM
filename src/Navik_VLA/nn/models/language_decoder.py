"""A pretrained, fine-tunable LLM as Navik-VLA's decoder (replaces the built-in DecoderTransformer)."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.core.config.tokens import get_universal_special_tokens
from Navik_VLA.nn.models.llm_registry import register_hale_wam_llms
from Navik_VLA.nn.models.lora_targets import resolve_lora_target_modules
from Navik_VLA.nn.models.molora_adapter import MoLoRAAdapter


class PretrainedLanguageDecoder(nn.Module):
    """Any registered HaleBlocks or Apache-2.0 LLM backbone, bridged to the VLA's ``emb_dim`` space.

    Universal special tokens (``<image>``, ``<halo_action>``, ``<state>``, ``<halo_world_video>``,
    and discrete ``<act_0>..<act_{bins-1}>`` action tokens) are registered on the tokenizer
    *before* LoRA / freezing is applied so embeddings are resized and trained consistently across
    every LLM family.
    """

    def __init__(self, config) -> None:
        super().__init__()
        from hale_core.nn.llm import (
            configure_finetuning,
            load_language_backbone,
        )

        register_hale_wam_llms()
        # 1. Load the LLM and add universal VLA + discrete action tokens before LoRA wrapping.
        action_bins = int(getattr(config, "action_token_bins", 256))
        tokens = get_universal_special_tokens(action_token_bins=action_bins)
        backbone_cfg = config.llm_backbone_config()
        backbone_name = str(backbone_cfg.name)
        if backbone_name.startswith("sa2va-"):
            from Navik_VLA.nn.models.sa2va_text_tower import load_sa2va_text_backbone

            backbone = load_sa2va_text_backbone(backbone_cfg)
        elif backbone_name.startswith("ouro-"):
            from Navik_VLA.nn.models.ouro_backbone import load_ouro_backbone

            backbone = load_ouro_backbone(backbone_cfg)
        else:
            backbone = load_language_backbone(backbone_cfg)
        token_ids = backbone.add_special_tokens(tokens) if tokens else []

        raw_target = getattr(config, "llm_lora_target", None)
        if raw_target is None:
            raw_target = getattr(config, "llm_lora_target_modules", None)
        molora_enabled = bool(getattr(config, "llm_molora_enabled", False))
        if backbone_cfg.finetune == "lora" and molora_enabled:
            resolved_targets = resolve_lora_target_modules(
                raw_target,
                model=backbone.base,
                default_targets=backbone.default_lora_targets(),
            )
            frozen_cfg = backbone_cfg.model_copy(update={"finetune": "frozen"})
            configure_finetuning(backbone, frozen_cfg)
            MoLoRAAdapter.apply(
                backbone.base,
                target_modules=resolved_targets,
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
            backbone.base.get_input_embeddings().weight.requires_grad_(train_emb)
            lm_head = getattr(backbone.base, "lm_head", None)
            if lm_head is not None and hasattr(lm_head, "weight"):
                lm_head.weight.requires_grad_(train_emb)
        else:
            if backbone_cfg.finetune == "lora" and raw_target is not None:
                resolved_targets = resolve_lora_target_modules(
                    raw_target,
                    model=backbone.base,
                    default_targets=backbone.default_lora_targets(),
                )
                backbone_cfg = backbone_cfg.model_copy(
                    update={"lora": backbone_cfg.lora.model_copy(update={"target_modules": resolved_targets})}
                )
            configure_finetuning(backbone, backbone_cfg)
        self.llm = backbone
        ids = dict(zip(tokens, token_ids, strict=True))
        # 2. Write the resolved ids back into config so dataloaders and heads agree.
        config.image_token_id = ids["<image>"]
        config.action_token_id = ids["<halo_action>"]
        config.state_token_id = ids["<state>"]
        config.world_video_token_id = ids["<halo_world_video>"]
        if action_bins > 0 and "<act_0>" in ids:
            config.action_token_first_id = ids["<act_0>"]
        config.vocab_size = self.llm.vocab_size

        hidden = self.llm.hidden_size
        self.to_llm = nn.Linear(config.emb_dim, hidden) if hidden != config.emb_dim else nn.Identity()
        self.from_llm = nn.Linear(hidden, config.emb_dim) if hidden != config.emb_dim else nn.Identity()
        for layer in (self.to_llm, self.from_llm):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    @property
    def tokenizer(self):
        """The LLM's tokenizer, including all universal VLA and discrete action tokens."""
        return self.llm.tokenizer

    @property
    def hidden_size(self) -> int:
        return self.llm.hidden_size

    def embed_text(self, input_ids: torch.Tensor) -> torch.Tensor:
        """``(B, L)`` -> ``(B, L, hidden_size)`` LLM token embeddings."""
        return self.llm.embed_tokens(input_ids)

    def project_in(self, x: torch.Tensor) -> torch.Tensor:
        """VLA-space embeddings (images, states) ``(..., emb_dim)`` -> ``(..., hidden_size)``."""
        return self.to_llm(x)

    def forward(
        self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, token_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the LLM over the spliced sequence and project states back to ``emb_dim``."""
        dtype = self.llm.embedding_parameters()[0].dtype
        embeds = inputs_embeds.to(dtype)  # [B, L, hidden_size]
        out = self.llm(inputs_embeds=embeds, attention_mask=attention_mask, token_ids=token_ids)
        hidden = out.hidden_states  # [B, L, hidden_size]
        if isinstance(self.from_llm, nn.Linear):
            hidden = hidden.to(self.from_llm.weight.dtype)  # [B, L, hidden_size]
        projected = self.from_llm(hidden)  # [B, L, emb_dim]
        logits = out.logits.float()  # [B, L, vocab_size]
        return logits, projected
