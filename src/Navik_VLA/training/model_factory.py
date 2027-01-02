"""Turn the training arguments into the model that gets trained."""

from __future__ import annotations

import argparse

import torch
from loguru import logger
from torch import nn

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.config.overrides import (
    apply_model_overrides,
    format_model_overrides_summary,
    parse_model_options,
)
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.dual_system import DualSystemVLA, resolve_dual_system_config
from Navik_VLA.dual_system.config import parse_overrides
from Navik_VLA.metrics.diagnostics.param_count import log_module_parameters
from Navik_VLA.nn.models.navik_vla import NavikVLM


class ModelFactory:
    """Builds ``NavikVLMConfig``, the ``NavikVLM`` and, if asked for, the dual system around it.

    Args:
        args: parsed training arguments.
    """

    #: fewest future frames a training run may predict
    MIN_PREDICT_FRAMES = 5

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def config(self) -> NavikVLMConfig:
        """The model config: flags first, then YAML / ``--model_option`` fields without a flag."""
        args = self.args
        # 1. Fields that have their own flag.
        num_cameras = (
            len(args.sim_cameras)
            if args.dataset == "simulation_bc" and getattr(args, "sim_cameras", None)
            else (len(args.droid_cameras) if args.droid_cameras else 1)
        )
        wm_cams = (
            len(args.sim_predict_cameras)
            if args.dataset == "simulation_bc" and getattr(args, "sim_predict_cameras", None)
            else num_cameras
        )
        num_predict_frames = getattr(args, "num_predict_frames", None)
        if num_predict_frames is None:
            pred_h = getattr(args, "prediction_horizon_seconds", None)
            wm_fps = float(getattr(args, "world_model_fps", 2.0) or 2.0)
            if pred_h is not None and pred_h > 0:
                from decimal import ROUND_HALF_UP, Decimal

                per_cam = max(
                    1,
                    int(Decimal(str(float(pred_h) * wm_fps)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
                )
                num_predict_frames = per_cam * max(1, wm_cams)
            else:
                num_predict_frames = 5 * max(1, wm_cams)
            args.num_predict_frames = num_predict_frames
        config = NavikVLMConfig(
            action_dim=args.action_dim,
            state_dim=args.state_dim,
            action_chunk_size=args.action_chunk_size,
            num_visual_predict_frames=num_predict_frames,
            proj_type=args.projector_type,
            world_model_targets=tuple(args.world_model_targets),
            num_cameras=num_cameras,
            world_model_num_cameras=wm_cams,
        )
        if args.num_query_tokens is not None:
            config.qformer_num_queries = args.num_query_tokens
            config.gated_xattn_num_latents = args.num_query_tokens
        if args.visual_loss_weight is not None:
            config.visual_loss_weight = args.visual_loss_weight
        # 2. Vision encoder & projector finetuning flags.
        config.vision_encoder = args.vision_encoder
        config.vision_model_id = args.vision_model_id
        config.vision_freeze = args.vision_freeze
        if getattr(args, "finetune_vision", None) is not None:
            config.vision_freeze = not args.finetune_vision
        config.finetune_projector = bool(getattr(args, "finetune_projector", True))
        config.prediction_horizon_seconds = float(
            getattr(args, "prediction_horizon_seconds", None) or 3.0
        )
        config.history_horizon_seconds = float(
            getattr(args, "history_horizon_seconds", None) or 1.0
        )
        config.world_model_fps = float(getattr(args, "world_model_fps", None) or 2.0)
        config.num_sample_frames = int(getattr(args, "moma_num_frames", 3) or 3)
        # 3. Optional pretrained LLM decoder.
        config.llm_backbone = args.llm_backbone
        config.llm_model_id = args.llm_model_id
        config.llm_checkpoint = args.llm_checkpoint
        config.llm_finetune = args.llm_finetune
        config.llm_lora_r, config.llm_lora_alpha = args.llm_lora_r, args.llm_lora_alpha
        config.llm_lora_dropout = args.llm_lora_dropout
        config.llm_lora_target = getattr(args, "llm_lora_target", None)
        config.llm_lora_train_embeddings = not args.llm_freeze_embeddings
        config.llm_molora_enabled = bool(getattr(args, "llm_molora_enabled", False))
        config.llm_molora_num_experts = int(getattr(args, "llm_molora_num_experts", 4))
        config.llm_molora_top_k = int(getattr(args, "llm_molora_top_k", 2))
        config.llm_molora_routing = str(getattr(args, "llm_molora_routing", "top_k"))
        config.llm_molora_router_temp = float(getattr(args, "llm_molora_router_temp", 1.0))
        config.llm_molora_router_noise = float(getattr(args, "llm_molora_router_noise", 0.0))
        config.llm_molora_balance_loss_weight = float(
            getattr(args, "llm_molora_balance_loss_weight", 0.01)
        )
        config.llm_molora_z_loss_weight = float(getattr(args, "llm_molora_z_loss_weight", 0.001))
        config.llm_dtype = args.llm_dtype
        config.llm_gradient_checkpointing = args.llm_gradient_checkpointing
        config.llm_attn_implementation = args.llm_attn_implementation
        config.prompt_template = getattr(args, "prompt_template", "auto")
        if getattr(args, "system_prompt", None):
            config.system_prompt = args.system_prompt
        # 4. Dual system.
        config.dual_system = args.dual_system
        config.dual_system_options = parse_overrides(args.dual_system_option) or None
        # 5. Everything else, from the YAML (--config) and --model_option KEY=VALUE.
        overrides = {**getattr(args, "model_overrides", {}), **parse_model_options(args.model_option)}
        if overrides:
            apply_model_overrides(config, overrides)
            logger.info("Model Overrides Summary:\n{}", format_model_overrides_summary(overrides))
        if config.enable_visual_dit and config.num_visual_predict_frames < self.MIN_PREDICT_FRAMES:
            raise NavikVLAConfigError(
                f"the world model must predict at least {self.MIN_PREDICT_FRAMES} frames, "
                f"got num_predict_frames={config.num_visual_predict_frames}"
            )
        return config

    def build(self, config: NavikVLMConfig, device: torch.device) -> tuple[NavikVLM, nn.Module | None]:
        """``(model, dual)``; ``dual`` is ``None`` for the single-system VLA."""
        model = NavikVLM(config=config).to(device)
        log_module_parameters(model, model_name="NavikVLM", logger_fn=logger)
        dual_config = resolve_dual_system_config(config.dual_system, config.dual_system_options)
        if dual_config is None:
            return model, None
        logger.info("dual-system VLA: {} ({})", dual_config.name, dual_config.notes or "custom")
        return model, DualSystemVLA(model, dual_config).to(device)
