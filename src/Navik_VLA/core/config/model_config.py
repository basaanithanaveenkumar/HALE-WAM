"""
Model configuration for Navik-VLA.
"""

from __future__ import annotations

from dataclasses import dataclass

from Navik_VLA.core.exceptions import NavikVLAConfigError


@dataclass
class NavikVLMConfig:
    """All hyper-parameters for NavikVLM in one place."""

    # Tokenizer / vocabulary (auto-set from special_tokens.json)
    # Using HuggingFaceTB/cosmo2-tokenizer (SmolLM tokenizer, 49152 base vocab)
    # which uses the same ChatML format as Qwen2.5 but is 3x smaller.
    vocab_size: int = 49156  # cosmo2-tokenizer (49152) + 4 custom tokens

    # Special token IDs (from src/Navik_VLA/config/special_tokens.json)
    image_token_id: int = 49152
    action_token_id: int = 49153
    state_token_id: int = 49154
    world_video_token_id: int = 49155

    # Shared embedding dimension
    emb_dim: int = 512

    # Vision encoder (ViT)
    img_size: int = 224
    patch_size: int = 16
    in_chans: int = 3
    vit_num_layers: int = 6
    vit_num_heads: int = 16
    vit_mlp_dim: int = 512
    vit_drop: float = 0.0

    # Vision encoder selection (mirrors Hale-VLM's vision.encoder):
    #   "vit"    the built-in VisTransformer above (trained from scratch; default)
    #   "siglip" / "clip"  pretrained Hub towers (vision_model_id; img_size must match)
    # Any name registered in models/vision_encoders/vision_encoder_registry.py works too; the
    # factory checks the name when the model is built, so a plugin adds one without editing this.
    vision_encoder: str = "vit"
    vision_model_id: str | None = None          # siglip/clip/dinov2/internvit/timm repo
    vision_pretrained: bool = True              # False = random weights for offline tests
    vision_freeze: bool | None = None           # None: frozen for pretrained encoders, trained for "vit"
    finetune_projector: bool = True             # train or freeze the vision -> LLM projector
    vision_num_tokens: int | None = None        # set by the encoder (or lifter) when built

    # 2D -> 3D / BEV spatial lifting (Halos-lift); "none" disables lifting
    lifting_type: str = "none"
    lifting_out_channels: int | None = None
    lifting_channels: int = 128
    lifting_resolution: tuple[int, int, int] = (12, 12, 4)
    lifting_x_bounds: tuple[float, float] = (0.1, 1.3)
    lifting_y_bounds: tuple[float, float] = (-0.6, 0.6)
    lifting_z_bounds: tuple[float, float] = (-0.3, 0.7)
    lifting_num_layers: int = 2
    lifting_num_heads: int = 4
    lifting_depth_bins: int | None = 16
    lifting_default_fov_deg: float = 70.0
    lifting_output_triplanes: bool = True
    lifting_share_image_features: bool = False

    # Decoder transformer
    dec_num_layers: int = 8
    dec_num_heads: int = 16
    dec_mlp_dim: int = 512
    dec_drop: float = 0.0

    # MoE (DeepseekMoE) - used inside each TransformerBlock
    use_moe: bool = True                  # False -> standard MLP FFN
    moe_hid_scale: float = 1.2            # hidden dim = round(emb_dim * scale)
    moe_num_routed_experts: int = 6
    moe_top_k: int = 2
    moe_num_shared_experts: int = 2
    moe_router: str = "noisy_best_k"      # "noisy_best_k" or "best_k" (nn/moe/registry.py)

    # Positional embeddings
    # Positions of the built-in decoder: "rope" (rotary, in attention) or "learned" (added table;
    # checkpoints from before RoPE). A pretrained LLM brings its own.
    use_mot: bool = False                 # True: Mixture of Transformers (nn/mot) instead of the single decoder
    pos_encoding: str = "rope"
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2000   # table size for "learned" only

    # Language backbone. None keeps the built-in decoder above (token_embedding + causal_decoder +
    # lm_head, cosmo2 tokenizer). Any name from hale_core.nn.llm.list_llm_backbones() - e.g.
    # "smollm2-360m", "qwen3-1.7b", "smollm3-3b", or the text tower of a natively multimodal model
    # ("qwen3.5-0.8b", "smolvlm2-256m", "visionpsy2-490m", "gemma4-e4b", "ministral3-3b"),
    # or "hale-autoregressive" with llm_checkpoint - replaces it with that pretrained causal LM,
    # fine-tuned with LoRA / full / frozen. Its tokenizer then defines every token id.
    llm_backbone: str | None = None
    llm_model_id: str | None = None          # override the registered Hub repo / local path
    llm_checkpoint: str | None = None        # NavikDiffusionLLM .pt for hale-* backbones
    llm_finetune: str = "lora"               # lora | full | frozen
    llm_lora_r: int = 16
    llm_lora_alpha: int = 32
    llm_lora_dropout: float = 0.05
    llm_lora_target: str | list[str] | None = None
    llm_lora_target_modules: list[str] | None = None
    # The VLA's special tokens (<image>, <halo_action>, <state>, <halo_world_video>) are new to
    # a pretrained vocabulary; their embeddings must be learned, so train embeddings by default.
    llm_lora_train_embeddings: bool = True
    llm_molora_enabled: bool = False
    llm_molora_num_experts: int = 4
    llm_molora_top_k: int = 2
    llm_molora_routing: str = "top_k"
    llm_molora_router_temp: float = 1.0
    llm_molora_router_noise: float = 0.0
    llm_molora_balance_loss_weight: float = 0.01
    llm_molora_z_loss_weight: float = 0.001
    llm_dtype: str = "bfloat16"
    llm_gradient_checkpointing: bool = False
    llm_attn_implementation: str | None = "sdpa"   # Gemma 2/3/4: "eager" (logit soft-capping)
    llm_trust_remote_code: bool | None = None    # None = auto for custom models
    prompt_template: str = "auto"                # LLaMA-Factory chat template ("auto", "qwen", "llama3", ...)

    # Dual-system VLA (src/Navik_VLA/dual_system, docs/dual_system.md): "none" keeps the
    # single-system Navik-VLA. A preset - basic, lcb, dp_vla, hirt, robodual, dexvla, openhelix -
    # or "custom" turns this model into System 2 and adds a fast System 1 policy fed by a latent.
    dual_system: str = "none"
    dual_system_options: dict | None = None   # overrides, e.g. {"latent": "pooled", "async_steps": 4}

    # Image projector (vision encoder -> decoder token space)
    proj_vision_dim: int | None = None   # defaults to emb_dim
    proj_llm_dim: int | None = None      # defaults to emb_dim
    # "mlp"                   3-layer MLP, one decoder token per ViT patch (default)
    # "qformer"               BLIP-2 style learned queries -> qformer_num_queries tokens
    # "gated_cross_attention" Flamingo style tanh-gated cross-attention -> gated_xattn_num_latents tokens
    proj_type: str = "mlp"

    # Q-Former (proj_type="qformer")
    qformer_num_queries: int = 32
    qformer_hidden_dim: int | None = None   # None -> min(proj_llm_dim, 768); divisible by num_heads
    qformer_num_layers: int = 2
    qformer_num_heads: int = 8
    qformer_cross_attention_freq: int = 1   # cross-attend to the image in every N-th layer
    qformer_ffn_mult: int = 4
    qformer_dropout: float = 0.0

    # Gated cross-attention (proj_type="gated_cross_attention")
    gated_xattn_num_latents: int = 32
    gated_xattn_hidden_dim: int | None = None
    gated_xattn_num_layers: int = 2
    gated_xattn_num_heads: int = 8
    gated_xattn_ffn_mult: int = 4
    gated_xattn_dropout: float = 0.0
    gated_xattn_gate_init: float = 1.0      # 0.0 = Flamingo identity start; >0 lets images flow at step 0

    # Action decoder
    action_dim: int = 7                  # output dims (e.g. 6-DOF + gripper)
    action_hidden_dims: tuple[int, ...] = (512, 256)
    action_chunk_size: int = 16          # predict N future steps at once
    action_dropout: float = 0.1
    action_use_layernorm: bool = True

    # State encoder
    state_dim: int = 32                  # raw proprioceptive state dims
    state_hidden_dims: tuple[int, ...] = (256, 512)
    state_dropout: float = 0.1
    state_use_layernorm: bool = True

    # ACT Flow matching action decoder + Stochastic SDE RL sampler
    flow_hidden_dim: int = 768           # ACT transformer width in flow velocity network
    flow_time_embed_dim: int = 128       # dim of sinusoidal time embedding
    flow_num_layers: int = 4             # number of ACT flow transformer blocks
    flow_num_heads: int = 12             # attention heads per ACT block
    flow_mlp_ratio: float = 4.0          # FFN expansion factor in ACT blocks
    flow_dropout: float = 0.0            # dropout inside ACT flow blocks
    flow_prediction: str = "data"        # what the head outputs: "data" (clean chunk) or "velocity"
    flow_num_ode_steps: int = 24        # Euler integration steps at inference
    flow_sde_enabled: bool = False       # True: inject Gaussian step noise for tractable RL log-probs
    flow_sde_sigma: float = 0.15         # SDE diffusion noise scale
    flow_sde_schedule: str = "cosine"    # constant | cosine | linear_decay
    flow_num_trajectories: int = 1       # parallel candidate trajectories (N) for RL & depth ranking
    delta_actions_enabled: bool = False  # opt-in: predict a_{t+k} - s_t (disabled by default)
    action_smoothness_weight: float = 0.0  # opt-in: 2nd-order chunk smoothness loss (disabled by default)

    # DiT world model (models/visual_prediction)
    dit_in_channels: int = 3               # default RGB; overridden per head when needed
    dit_out_channels: int = 3                # velocity has same layout as x (flow matching)

    # RGB channels of the predicted frames
    rgb_channels: int = 3

    dit_time_freq_dim: int = 512      # sinusoidal timestep embedding size - matches dit_hidden_size
    dit_patch_size: int = 8            # 224/8 = 28x28 = 784 tokens (4x finer than patch=16)
    dit_hidden_size: int = 512          # matches emb_dim - no context compression loss
    dit_depth: int = 8                  # twice the velocity-field capacity
    dit_num_heads: int = 8              # hidden/heads = 64 (same ratio as before)
    dit_mlp_ratio: float = 4.0
    dit_dropout: float = 0.0
    dit_max_resolution: int = 224        # pixel resolution of the DiT input (same as img_size)
    dit_rgb_in_channels: int = 3         # convenience mirrors for make_dit_config
    dit_spatial_highway_channels: int = 0  # present-frame spatial highway input channels (0=off, 3=RGB)
    dit_spatial_highway_gate_init: float = 0.1  # initial gate for present-frame spatial highway
    dit_dino_alignment: str = "repa"     # "repa" (intermediate DINOv2 cosine alignment) | "joint_flow"
    dit_decoder_type: str = "patch_linear"  # "patch_linear" | "conv_decoder" | "dino_latent_decoder" | "dino_latent_flow"
    dit_upsampler: str = "bilinear"  # "bilinear" | "dysample"
    dit_dino_pca_dim: int = 128
    dit_dino_temporal_stack: int = 1
    dit_timestep_shift: float = 1.0
    num_action_query_tokens: int = 1
    num_world_tokens_per_frame: int = 1
    nimbus_transformer_enabled: bool = False
    nimbus_model_dim: int = 768
    nimbus_num_loops: int = 4
    nimbus_num_heads: int = 12
    nimbus_num_experts: int = 8
    nimbus_top_k: int = 2
    nimbus_expert_hidden: int = 1920
    nimbus_gate_init: float = 1e-4
    nimbus_capacity_factor: float = 1.25
    nimbus_z_loss_weight: float = 1e-3
    nimbus_balance_loss_weight: float = 1e-2
    nimbus_lr_scale: float = 0.5
    nimbus_truncate_backprop_loops: int | None = 2
    world_model_motion_loss_alpha: float = 0.0
    world_model_motion_loss_tau: float = 0.15
    dit_modality_decoders: bool = True   # per-modality 3x3 pixel refinement heads on unpatchified DiT output
    dit_spatial_cross_attn: bool = True  # mid-stack spatial + action cross-attention in DiT
    dit_temporal_attn: bool = True       # mid-stack 1-D temporal self-attention across predicted frames
    dit_cfg_dropout_prob: float = 0.0    # conditioning dropout prob (0.0 when guidance_scale == 1.0)
    dit_num_sample_steps: int = 4       # MeanFlow network evaluations per predicted frame
    # MeanFlow (models/visual_prediction/mean_flow.py)
    meanflow_ratio: float = 0.25        # share of samples with r < t; the rest are plain flow matching
    meanflow_time_mean: float = -0.4    # logit-normal times biased toward noise start (Geng et al. 2025)
    meanflow_time_std: float = 1.0      # concentrated logit-normal spread around noise-to-data bridge
    meanflow_adaptive_power: float = 0.5  # loss weight 1/(error+eps)^power; 0 = plain MSE
    meanflow_adaptive_eps: float = 1e-3
    meanflow_warmup_steps: int = 200    # pure flow-matching (ratio=0) warmup before ramping MeanFlow JVP
    world_model_prior_bridge: bool = True  # Gaussian-perturbed VLM latent spatial prior x0 = mu_prior + sigma*eps
    world_model_prior_std: float = 1.0

    # What the world model predicts: any subset of ("rgb", "depth", "normal", "optical_flow");
    # RGB and normals can be omitted cleanly (e.g. ("depth",) or ("depth", "optical_flow")).
    world_model_targets: tuple = ("depth", "normal")
    world_model_context_window: int = 3
    prediction_horizon_seconds: float = 3.0
    history_horizon_seconds: float = 1.0
    world_model_fps: float = 2.0
    num_sample_frames: int = 3
    num_cameras: int = 1                  # cameras per sample; the world model predicts each one's frames
    world_model_num_cameras: int | None = None  # cameras predicted by world model (null = num_cameras)
    rgb_flow_weight: float = 0.25
    rgb_multiscale_weight: float = 0.1         # with RGB next to geometry, its flow error counts least
    geometry_loss_weight: float = 1.0     # weight of the depth/normal/consistency terms in the visual loss
    depth_loss_weight: float = 1.0
    depth_residual_loss_weight: float = 1.0
    depth_temporal_weight: float = 0.0    # Video Depth Anything-style temporal gradient matching weight
    normal_loss_weight: float = 1.0
    consistency_loss_weight: float = 0.1
    optical_flow_loss_weight: float = 1.0
    optical_flow_smoothness_weight: float = 0.1
    dino_loss_weight: float = 1.0
    dino_model_name: str = "vit_small_patch14_dinov2"
    dino_pretrained: bool = True
    dino_precompute: bool = False        # true: precompute DINOv2 targets on disk & release GPU encoder before training
    ego_motion_enabled: bool = False      # 6-DoF relative camera ego-motion SE(3) prediction head
    ego_motion_loss_weight: float = 0.5
    ego_motion_condition_dit: bool = False  # inject predicted 6-DoF ego-motion into DiT frame_conditions
    ego_motion_all_cameras: bool = False    # predict 6-DoF ego-motion for all input camera variants
    ego_motion_num_cameras: int = 3         # number of camera variants for MultiCameraEgoMotionHead
    world_model_num_depth_hypotheses: int = 1  # N candidate future depth rollouts paired with N trajectories
    depth_action_consistency_enabled: bool = True  # geometric depth-action alignment enabled by default
    depth_multiscale_weight: float = 0.5  # first and second derivatives of depth over a scale pyramid
    normal_multiscale_weight: float = 0.5  # first derivatives of the normals over the same pyramid
    multiscale_levels: int = 4

    # Gradient checkpointing - recomputes activations on backward instead of storing them.
    # Saves ~40% activation memory on the decoder at ~33% extra compute cost.
    gradient_checkpointing: bool = True

    # World model (``VisualDiTPredictor``)
    enable_visual_dit: bool = True      # False -> omit heads (e.g. old checkpoints)
    visual_loss_weight: float = 8.0      # increased to push more training signal into DiT head
    # Number of future frames the DiT head is asked to predict (configurable).
    # The dataloader samples num_sample_frames (context) + num_visual_predict_frames
    # (targets) and returns them as "images" and "future_frames" respectively.
    num_visual_predict_frames: int = 5   # focus capacity on near-future frames

    # Statistics the datasets normalise images with; image-space losses undo them.
    img_mean: tuple = (0.485, 0.456, 0.406)
    img_std: tuple = (0.229, 0.224, 0.225)

    # Action output: "flow" = the flow-matching head (default), "tokens" = RT-2-style action
    # tokens written by the decoder, "both" = trained together (inference picks one).
    # With tokens the vocabulary grows by action_token_bins tokens <act_0>.. after the 4 custom ones.
    action_decoding: str = "flow"
    action_token_bins: int = 64
    action_token_first_id: int | None = None
    action_token_steps: int | None = None   # future steps written as tokens; None = action_chunk_size

    # System prompt. It must not spell out a special token: every <halo_action> in the
    # sequence is treated as a place to predict actions.
    system_prompt: str = (
        "You are HALE-WAM, a robot manipulation policy. "
        "Inputs: a task instruction, a history of camera images labelled by view, and the robot's proprioceptive state. "
        "When asked to act, track 3D object-gripper geometry and output a smooth, collision-free action trajectory that advances the task. "
        "When asked to describe, report only what is visible in the images or given in the state."
    )

    def __post_init__(self) -> None:
        valid = ("mlp", "pixel_unshuffle", "qformer", "gated_cross_attention")
        if self.proj_type not in valid:
            raise NavikVLAConfigError(f"proj_type must be one of {valid}, got {self.proj_type!r}")
        if self.pos_encoding not in ("rope", "learned"):
            raise NavikVLAConfigError(f"pos_encoding must be rope or learned, got {self.pos_encoding!r}")
        if self.use_mot and self.llm_backbone is not None:
            raise NavikVLAConfigError("choose one decoder: use_mot or llm_backbone, not both")
        if self.lifting_share_image_features and self.lifting_type == "none":
            raise NavikVLAConfigError("lifting_share_image_features requires lifting_type != 'none'")
        if self.llm_finetune not in ("lora", "full", "frozen"):
            raise NavikVLAConfigError(f"llm_finetune must be lora, full or frozen, got {self.llm_finetune!r}")
        if self.llm_molora_enabled and self.llm_finetune != "lora":
            raise NavikVLAConfigError(
                f"llm_molora_enabled=True requires llm_finetune='lora', got {self.llm_finetune!r}"
            )
        if self.llm_molora_num_experts < 1:
            raise NavikVLAConfigError(
                f"llm_molora_num_experts must be >= 1, got {self.llm_molora_num_experts}"
            )
        if not (1 <= self.llm_molora_top_k <= self.llm_molora_num_experts):
            raise NavikVLAConfigError(
                f"llm_molora_top_k ({self.llm_molora_top_k}) must be in [1, {self.llm_molora_num_experts}]"
            )
        if self.llm_molora_routing not in ("top_k", "soft"):
            raise NavikVLAConfigError(
                f"llm_molora_routing must be 'top_k' or 'soft', got {self.llm_molora_routing!r}"
            )
        if self.llm_molora_router_temp <= 0.0:
            raise NavikVLAConfigError(
                f"llm_molora_router_temp must be > 0, got {self.llm_molora_router_temp}"
            )
        if self.llm_molora_router_noise < 0.0:
            raise NavikVLAConfigError(
                f"llm_molora_router_noise must be >= 0, got {self.llm_molora_router_noise}"
            )
        if self.llm_molora_balance_loss_weight < 0.0 or self.llm_molora_z_loss_weight < 0.0:
            raise NavikVLAConfigError("llm_molora aux loss weights must be >= 0")
        if self.action_decoding not in ("flow", "tokens", "both"):
            raise NavikVLAConfigError(
                f"action_decoding must be flow, tokens or both, got {self.action_decoding!r}"
            )
        if self.uses_action_tokens and self.llm_backbone is None and self.vocab_size == 49156:
            self.vocab_size = 49156 + int(self.action_token_bins)
        from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets

        self.world_model_targets = WorldModelTargets(self.world_model_targets).names  # checked, in order
        if self.num_cameras < 1:
            raise NavikVLAConfigError(f"num_cameras must be at least 1, got {self.num_cameras}")
        wm_cams = self.world_model_num_cameras or self.num_cameras
        if wm_cams > 1:
            if "rgb" in self.world_model_targets:
                raise NavikVLAConfigError("several cameras need world_model.targets without rgb: predicted RGB frames "
                                         "are chained from one frame to the next, which does not cross cameras")
            if self.num_visual_predict_frames % wm_cams:
                raise NavikVLAConfigError(f"num_predict_frames ({self.num_visual_predict_frames}) must be a multiple of "
                                         f"the {wm_cams} cameras: it counts every camera's frames")

    def __setstate__(self, state: dict) -> None:
        """Configs pickled in checkpoints from before ``world_model_targets`` keep their meaning:
        ``world_model_geometry`` True meant RGB, depth and normals; absent or False meant RGB only."""
        if "world_model_targets" not in state:
            geometry = state.pop("world_model_geometry", False)
            state["world_model_targets"] = ("rgb", "depth", "normal") if geometry else ("rgb",)
        self.__dict__.update(state)

    @property
    def uses_action_tokens(self) -> bool:
        """True when discrete ``<act_k>`` action tokens are trained/decoded."""
        return self.action_decoding in ("tokens", "both")

    @property
    def resolved_action_token_steps(self) -> int:
        """Number of future action steps emitted as discrete tokens."""
        return int(self.action_token_steps or self.action_chunk_size)

    @property
    def resolved_vision_freeze(self) -> bool:
        """Freeze pretrained towers by default; train the from-scratch ViT by default."""
        if self.vision_freeze is not None:
            return self.vision_freeze
        return self.vision_encoder != "vit"

    @property
    def uses_pretrained_llm(self) -> bool:
        """True when a registered LLM replaces the built-in decoder."""
        return self.llm_backbone is not None

    @property
    def uses_vlm_backbone(self) -> bool:
        """True when an end-to-end native VLM checkpoint supplies ViT + projector + LLM."""
        return self.vision_encoder in ("from_llm", "none") and self.llm_backbone is not None

    @property
    def uses_omni_backbone(self) -> bool:
        """Backward-compatible alias for :attr:`uses_vlm_backbone`."""
        return self.uses_vlm_backbone

    def llm_backbone_config(self):
        """HaleBlocks ``LLMBackboneConfig`` for the ``llm_*`` fields (imports HaleBlocks lazily)."""
        try:
            from hale_core.config.sections.llm_backbone import LLMBackboneConfig, LoRASettings
        except ImportError as exc:  # pragma: no cover - depends on the environment
            from hale_core.exceptions import MissingDependencyError

            raise MissingDependencyError(
                "hale_core.config.sections.llm_backbone",
                "llm_backbone needs a HaleBlocks with the LLM registry: pip install -e '.[finetune]'",
            ) from exc
        from Navik_VLA.nn.models.llm_registry import TRUST_REMOTE_CODE_BACKBONES

        trust = (
            self.llm_trust_remote_code
            if self.llm_trust_remote_code is not None
            else (self.llm_backbone in TRUST_REMOTE_CODE_BACKBONES)
        )
        raw_targets = self.llm_lora_target_modules
        if raw_targets is None and isinstance(self.llm_lora_target, list):
            raw_targets = self.llm_lora_target
        return LLMBackboneConfig(
            name=self.llm_backbone,
            model_id=self.llm_model_id,
            checkpoint=self.llm_checkpoint,
            finetune=self.llm_finetune,
            lora=LoRASettings(r=self.llm_lora_r, alpha=self.llm_lora_alpha, dropout=self.llm_lora_dropout,
                              target_modules=raw_targets,
                              train_embeddings=self.llm_lora_train_embeddings),
            dtype=self.llm_dtype,
            attn_implementation=self.llm_attn_implementation,
            trust_remote_code=trust,
            gradient_checkpointing=self.llm_gradient_checkpointing,
        )

    @property
    def num_image_tokens_per_image(self) -> int:
        """Decoder tokens one image occupies: ViT patches for ``mlp``, else the connector size."""
        if self.proj_type == "qformer":
            return self.qformer_num_queries
        if self.proj_type == "gated_cross_attention":
            return self.gated_xattn_num_latents
        if self.vision_num_tokens is not None:  # measured from the configured encoder
            return self.vision_num_tokens
        return (self.img_size // self.patch_size) ** 2
