"""CLI argument group registrar for vision encoder, validation, dual-system, and LLM flags."""

from __future__ import annotations

import argparse

from Navik_VLA.dual_system import PRESETS as DUAL_PRESETS


class ModelArgGroup:
    """Registers vision-encoder, validation, dual-system, and LLM-backbone CLI option groups."""

    @staticmethod
    def register(p: argparse.ArgumentParser) -> None:
        """Attach grouped model and validation arguments matching ``hale-wam-train`` defaults."""
        vis = p.add_argument_group("Vision encoder")
        vis.add_argument("--vision_encoder", default="vit",
                         help="vit: built-in ViT; siglip/clip: pretrained Hub tower; any name registered "
                              "in models/vision_encoders/vision_encoder_registry.py")
        vis.add_argument("--vision_model_id", default=None, help="siglip/clip repo (default: *-base-patch16-224)")
        vis.add_argument("--vision_freeze", default=None, action=argparse.BooleanOptionalAction,
                         help="freeze the encoder (default: frozen for pretrained encoders, trained for vit)")
        vis.add_argument("--finetune_vision", default=None, action=argparse.BooleanOptionalAction,
                         help="finetune the ViT vision encoder (overrides --vision_freeze)")
        vis.add_argument("--finetune_projector", default=True, action=argparse.BooleanOptionalAction,
                         help="finetune the vision-to-LLM projector")

        val = p.add_argument_group("Validation")
        val.add_argument("--val_fraction", type=float, default=0.0,
                         help="hold out this share of the training samples for validation (0 = off)")
        val.add_argument("--val_seed", type=int, default=0, help="seed of the held-out permutation")
        val.add_argument("--eval_every", type=int, default=1, help="validate every N epochs")
        val.add_argument("--eval_every_steps", type=int, default=0,
                         help="run held-out validation every N optimizer steps during training (0 = off)")
        val.add_argument("--eval_max_batches", type=int, default=None, help="cap validation batches")
        val.add_argument("--eval_flow_steps", type=int, default=None, help="Euler steps for action sampling")

        ds = p.add_argument_group("Dual-system VLA")
        ds.add_argument("--dual_system", default="none", choices=("none", "custom", *sorted(DUAL_PRESETS)),
                        help="none: single-system Navik-VLA; a preset / custom: NavikVLM becomes System 2 of a "
                             "slow/fast dual system")
        ds.add_argument("--dual_system_option", action="append", default=[], metavar="KEY=VALUE",
                        help="override a dual-system setting, e.g. latent=pooled, policy=diffusion, async_steps=4 "
                             "(repeatable)")

        llm = p.add_argument_group("LLM backbone (optional, replaces the built-in decoder)")
        llm.add_argument("--llm_backbone", default=None,
                         help="registered fine-tunable LLM (hale_core.nn.llm.list_llm_backbones()), e.g. "
                              "smollm2-360m, qwen3-1.7b, smollm3-3b, qwen3.5-0.8b, smolvlm2-256m, visionpsy2-490m, "
                              "gemma4-e4b, ministral3-3b, cosmos-reason2-2b, hale-autoregressive")
        llm.add_argument("--llm_model_id", default=None, help="override the registered Hub repo / local path")
        llm.add_argument("--llm_checkpoint", default=None, help="NavikDiffusionLLM .pt for hale-* backbones")
        llm.add_argument("--llm_finetune", default="lora", choices=("lora", "full", "frozen"))
        llm.add_argument("--llm_lora_r", type=int, default=16)
        llm.add_argument("--llm_lora_alpha", type=int, default=32)
        llm.add_argument("--llm_lora_dropout", type=float, default=0.05)
        llm.add_argument("--llm_lora_target", default=None,
                         help="LoRA target modules (LLaMA-Factory style: 'all', 'attention', 'mlp', "
                              "'default', or comma-separated names like 'q_proj,v_proj')")
        llm.add_argument("--llm_molora_enabled", default=False, action=argparse.BooleanOptionalAction,
                         help="enable Mixture of LoRAs (MoLoRA) input-routed adapters (default: false)")
        llm.add_argument("--llm_molora_num_experts", type=int, default=4)
        llm.add_argument("--llm_molora_top_k", type=int, default=2)
        llm.add_argument("--llm_molora_routing", default="top_k", choices=("top_k", "soft"))
        llm.add_argument("--llm_molora_router_temp", type=float, default=1.0)
        llm.add_argument("--llm_molora_router_noise", type=float, default=0.0)
        llm.add_argument("--llm_molora_balance_loss_weight", type=float, default=0.01)
        llm.add_argument("--llm_molora_z_loss_weight", type=float, default=0.001)
        llm.add_argument("--llm_freeze_embeddings", action="store_true",
                         help="keep token embeddings / LM head frozen (default: trained, so the VLA's new "
                              "special tokens are learned)")
        llm.add_argument("--llm_dtype", default="bfloat16", choices=("float32", "float16", "bfloat16"))
        llm.add_argument("--llm_gradient_checkpointing", action="store_true")
        llm.add_argument("--llm_attn_implementation", default="sdpa",
                         help="sdpa / eager / flash_attention_2 (Gemma: eager)")
