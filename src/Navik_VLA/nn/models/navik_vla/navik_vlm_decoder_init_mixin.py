"""Initialization helpers for NavikVLM backbone, decoder, projectors, and task heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from Navik_VLA.nn.blocks.heads import FlowActionDecoder, LMHead, StateEncoder
from Navik_VLA.nn.blocks.lifting import SpatialLifter
from Navik_VLA.nn.blocks.projectors import build_image_projector
from Navik_VLA.nn.layers.mot.expert_assignment import ExpertAssignment
from Navik_VLA.nn.layers.positional import build_positional_encoding
from Navik_VLA.nn.models.backbones import DecoderTransformer
from Navik_VLA.nn.models.language_decoder import PretrainedLanguageDecoder
from Navik_VLA.nn.models.mot.mot_transformer import MoTTransformer
from Navik_VLA.nn.models.omni import NativeVLMDecoder
from Navik_VLA.nn.models.vision_encoders import build_vision_encoder, encode_spatial_features
from Navik_VLA.nn.models.visual_prediction import VisualDiTPredictor


class NavikVLMDecoderInitMixin:
    """Constructs NavikVLM submodules in identical order for bit-for-bit reproducibility.

    Mixed into :class:`NavikVLM`; attaches submodules directly on ``self`` so ``state_dict``
    keys and RNG initialization order remain unchanged.
    """

    def _init_vision_and_language(self, network_config) -> int | None:
        """Build vision encoder, optional spatial lifter, and native VLM or LLM backbone."""
        self.vlm: NativeVLMDecoder | None = None
        self.spatial_lifter: SpatialLifter | None = None
        self.share_image_features: bool = bool(getattr(network_config, "lifting_share_image_features", False))
        raw_vision_dim: int | None = None
        if network_config.uses_vlm_backbone:
            self.vlm = NativeVLMDecoder(network_config)
            self.vit_vision_encoder = None
            self.language = self.vlm
            network_config.vision_num_tokens = self.vlm.num_tokens_per_image
            return raw_vision_dim

        self.vit_vision_encoder, vision = build_vision_encoder(network_config)
        if network_config.lifting_type != "none":
            raw_vision_dim = self._init_spatial_lifter(network_config, vision)
        else:
            if network_config.vision_encoder != "vit":
                network_config.proj_vision_dim = vision.output_dim
            network_config.vision_num_tokens = vision.num_tokens

        # Language decoder: a pretrained LLM when config.llm_backbone is set, else built-in.
        self.language = PretrainedLanguageDecoder(network_config) if network_config.uses_pretrained_llm else None
        if self.language is None and network_config.action_decoding != "flow":
            min_vocab = 49156 + int(network_config.action_token_bins)
            if network_config.vocab_size < min_vocab:
                network_config.vocab_size = min_vocab
        return raw_vision_dim

    def _init_spatial_lifter(self, network_config, vision) -> int:
        """Probe vision encoder feature shape and construct the configured SpatialLifter."""
        with torch.no_grad():
            was_training = self.vit_vision_encoder.training
            self.vit_vision_encoder.eval()
            dummy_spatial = encode_spatial_features(
                self.vit_vision_encoder,
                torch.zeros(1, network_config.in_chans, network_config.img_size, network_config.img_size),
            )
            self.vit_vision_encoder.train(was_training)
        _, c_feat, h_f, w_f = dummy_spatial.shape
        lift_out_ch = network_config.lifting_out_channels or c_feat
        raw_vision_dim = int(vision.output_dim)
        self.spatial_lifter = SpatialLifter(
            lifting_type=network_config.lifting_type,
            in_channels=c_feat,
            out_channels=lift_out_ch,
            image_size=(network_config.img_size, network_config.img_size),
            feature_size=(h_f, w_f),
            num_cameras=network_config.num_cameras,
            lift_channels=network_config.lifting_channels,
            x_bounds=network_config.lifting_x_bounds,
            y_bounds=network_config.lifting_y_bounds,
            z_bounds=network_config.lifting_z_bounds,
            resolution=network_config.lifting_resolution,
            num_layers=network_config.lifting_num_layers,
            num_heads=network_config.lifting_num_heads,
            depth_bins=network_config.lifting_depth_bins or 16,
            default_fov_deg=network_config.lifting_default_fov_deg,
            output_triplanes=getattr(network_config, "lifting_output_triplanes", True),
        )
        network_config.proj_vision_dim = lift_out_ch
        extra_2d = max(1, network_config.num_cameras) * int(vision.num_tokens) if self.share_image_features else 0
        network_config.vision_num_tokens = self.spatial_lifter.num_tokens + extra_2d
        return raw_vision_dim

    def _init_decoder(self, network_config) -> None:
        """Build the built-in causal/MoT decoder and its tables when no LLM is used."""
        self.causal_decoder = None
        self.mot_decoder = None
        if self.language is not None:
            return
        decoder_settings = dict(
            num_layers=network_config.dec_num_layers,
            emb_dim=network_config.emb_dim,
            num_heads=network_config.dec_num_heads,
            mlp_dim=network_config.dec_mlp_dim,
            drop_fact=network_config.dec_drop,
            use_moe=network_config.use_moe,
            moe_hid_scale=network_config.moe_hid_scale,
            moe_num_routed_experts=network_config.moe_num_routed_experts,
            moe_top_k=network_config.moe_top_k,
            moe_num_shared_experts=network_config.moe_num_shared_experts,
            moe_router=network_config.moe_router,
            gradient_checkpointing=getattr(network_config, "gradient_checkpointing", True),
        )
        if network_config.use_mot:
            self.mot_decoder = MoTTransformer(**decoder_settings)
            self.assign_experts = ExpertAssignment(
                network_config.world_video_token_id, network_config.action_token_id
            )
        else:
            self.causal_decoder = DecoderTransformer(**decoder_settings)
        self.token_embedding = nn.Embedding(network_config.vocab_size, network_config.emb_dim)
        self.positional_encoding = build_positional_encoding(
            network_config.pos_encoding,
            emb_dim=network_config.emb_dim,
            head_dim=network_config.emb_dim // network_config.dec_num_heads,
            max_length=network_config.max_position_embeddings,
            theta=network_config.rope_theta,
        )
        self.lm_head = LMHead(hidden_size=network_config.emb_dim, vocab_size=network_config.vocab_size)

    def _init_projectors_and_state(self, network_config, raw_vision_dim: int | None) -> None:
        """Build vision/tri-plane projectors and the robot state encoder."""
        finetune_proj = bool(getattr(network_config, "finetune_projector", True))
        self.triplane_projectors: nn.ModuleDict | None = None
        self.plane_type_embeddings: nn.ParameterDict | None = None
        self.raw_image_projector: nn.Module | None = None
        self.raw_image_type_embedding: nn.Parameter | None = None
        if self.vlm is not None:
            self.image_projector = None
        elif self.spatial_lifter is not None and self.spatial_lifter.triplane_mode:
            self.triplane_projectors = nn.ModuleDict(
                {name: build_image_projector(network_config) for name in ("xy", "xz", "yz")}
            )
            self.triplane_projectors.requires_grad_(finetune_proj)
            # Learned plane-identity offsets preserve axis orientation across concatenated plane tokens.
            self.plane_type_embeddings = nn.ParameterDict(
                {name: nn.Parameter(torch.zeros(1, 1, network_config.emb_dim)) for name in ("xy", "xz", "yz")}
            )
            for p in self.plane_type_embeddings.values():
                p.requires_grad_(finetune_proj)
            self.image_projector = None
        else:
            self.image_projector = build_image_projector(network_config)
            self.image_projector.requires_grad_(finetune_proj)
        if self.vlm is None and self.spatial_lifter is not None and self.share_image_features:
            self.raw_image_projector = build_image_projector(network_config, vision_dim=raw_vision_dim)
            self.raw_image_projector.requires_grad_(finetune_proj)
            self.raw_image_type_embedding = nn.Parameter(
                torch.zeros(1, 1, network_config.emb_dim), requires_grad=finetune_proj
            )
        self.state_encoder = StateEncoder(config=network_config)

    def _init_action_and_world_heads(self, network_config) -> None:
        """Build the FlowActionDecoder and optional VisualDiTPredictor world model."""
        action_dim_flat = network_config.action_chunk_size * network_config.action_dim
        self.flow_matching_action_decoder = FlowActionDecoder(
            action_dim_flat=action_dim_flat,
            obs_dim=network_config.emb_dim,
            hidden_dim=network_config.flow_hidden_dim,
            time_embed_dim=network_config.flow_time_embed_dim,
            prediction=network_config.flow_prediction,
            chunk_size=network_config.action_chunk_size,
            action_dim=network_config.action_dim,
            num_layers=network_config.flow_num_layers,
            num_heads=network_config.flow_num_heads,
            mlp_ratio=network_config.flow_mlp_ratio,
            dropout=network_config.flow_dropout,
        )
        self._warned_no_action_token = False
        self.action_chunk_size = network_config.action_chunk_size
        self.action_dim = network_config.action_dim
        self.flow_num_ode_steps = network_config.flow_num_ode_steps

        self.enable_visual_dit = getattr(network_config, "enable_visual_dit", True)
        if self.enable_visual_dit:
            n_pred = getattr(network_config, "num_visual_predict_frames", 1)
            self.meanflow_visual_predictor = VisualDiTPredictor(network_config, num_predict_frames=n_pred)
        else:
            self.meanflow_visual_predictor = None
