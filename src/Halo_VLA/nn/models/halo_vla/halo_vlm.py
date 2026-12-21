import torch
import torch.nn as nn
from loguru import logger

from Halo_VLA.core.config import HaloVLMConfig
from Halo_VLA.core.exceptions import ModelStateError

# Flow matching action decoder replaces MLP ActionDecoder
from Halo_VLA.nn.blocks.heads import FlowActionDecoder, LMHead, StateEncoder
from Halo_VLA.nn.blocks.lifting import SpatialLifter
from Halo_VLA.nn.blocks.projectors import build_image_projector
from Halo_VLA.nn.layers.mot.expert_assignment import ExpertAssignment
from Halo_VLA.nn.layers.positional import build_positional_encoding
from Halo_VLA.nn.models.backbones import DecoderTransformer
from Halo_VLA.nn.models.halo_vla.flow_action_head_mixin import FlowActionHeadMixin
from Halo_VLA.nn.models.halo_vla.visual_prediction_mixin import VisualPredictionMixin
from Halo_VLA.nn.models.language_decoder import PretrainedLanguageDecoder
from Halo_VLA.nn.models.mot.mot_transformer import MoTTransformer
from Halo_VLA.nn.models.omni import NativeVLMDecoder
from Halo_VLA.nn.models.vision_encoders import (
    build_vision_encoder,
    encode_features_and_spatial,
    encode_spatial_features,
)
from Halo_VLA.nn.models.visual_prediction import VisualDiTPredictor
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import _frame_pos_embedding


def pool_past_frame_embeddings_for_visual_dit(
    frame_stack: torch.Tensor,
    image_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Average the per-frame embeddings of the input frames: the world model's visual context.

    Every input frame is in the past. The frames to predict are held out by the datasets and
    never reach ``images``, so nothing has to be excluded here.

    Args:
        frame_stack: ``[B, N, emb_dim]``, one pooled embedding per input frame.
        image_mask: ``[B, N]`` (or longer), 1 for real frames. ``None`` means all are real.

    Returns:
        ``[B, emb_dim]``; zeros for a sample without any real frame.
    """
    B, N, _ = frame_stack.shape
    # 1. Which frame slots hold a real frame.
    if image_mask is not None:
        mask = image_mask[:, :N].to(device=frame_stack.device, dtype=frame_stack.dtype)  # [B, N]
    else:
        mask = frame_stack.new_ones(B, N)
    # 2. Masked mean over the frames.
    count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
    return (frame_stack * mask.unsqueeze(-1)).sum(dim=1) / count  # [B, emb_dim]


def spatiotemporal_frame_context_for_visual_dit(
    frame_tokens: torch.Tensor,
    image_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Preserve all spatial and temporal frame tokens ``[B, N * P, D]`` for DiT cross-attention.

    Adds sinusoidal temporal frame-index embeddings so frame order is preserved without collapsing
    spatial grids or temporal dynamics into a single pooled vector.
    """
    B, N, P, D = frame_tokens.shape
    frame_ids = torch.arange(N, device=frame_tokens.device)
    t_pos = _frame_pos_embedding(frame_ids, D).to(dtype=frame_tokens.dtype).view(1, N, 1, D)
    seq = frame_tokens + t_pos
    if image_mask is not None:
        mask = image_mask[:, :N].to(device=frame_tokens.device, dtype=frame_tokens.dtype)
        seq = seq * mask.view(B, N, 1, 1)
    return seq.reshape(B, N * P, D)


def _mean_lifting_metrics(frame_metrics: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average per-frame lifting diagnostics across every frame in a multi-frame batch."""
    if not frame_metrics:
        return {}
    keys = frame_metrics[0].keys()
    return {k: torch.stack([m[k] for m in frame_metrics if k in m]).mean() for k in keys}


class HaloVLM(VisualPredictionMixin, FlowActionHeadMixin, nn.Module):
    """Unified Vision-Language-Action + MeanFlow World-Action Model backbone."""

    def __init__(self, config: HaloVLMConfig | None = None, **kwargs):
        super().__init__()
        if config is None:
            config = HaloVLMConfig(**kwargs)
        self.config = config
        network_config = config
        self.last_lifting_metrics: dict[str, torch.Tensor] = {}

        # 1. Vision encoder + optional spatial lifting, OR end-to-end native VLM backbone.
        self.vlm: NativeVLMDecoder | None = None
        self.spatial_lifter: SpatialLifter | None = None
        self.share_image_features: bool = bool(getattr(network_config, "lifting_share_image_features", False))
        raw_vision_dim: int | None = None
        if network_config.uses_vlm_backbone:
            self.vlm = NativeVLMDecoder(network_config)
            self.vit_vision_encoder = None
            self.language = self.vlm
            network_config.vision_num_tokens = self.vlm.num_tokens_per_image
        else:
            self.vit_vision_encoder, vision = build_vision_encoder(network_config)
            if network_config.lifting_type != "none":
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
            else:
                if network_config.vision_encoder != "vit":
                    network_config.proj_vision_dim = vision.output_dim
                network_config.vision_num_tokens = vision.num_tokens
            # 2. Language decoder: a pretrained LLM when config.llm_backbone is set, else built-in.
            self.language = PretrainedLanguageDecoder(network_config) if network_config.uses_pretrained_llm else None
            if self.language is None and network_config.action_decoding != "flow":
                min_vocab = 49156 + int(network_config.action_token_bins)
                if network_config.vocab_size < min_vocab:
                    network_config.vocab_size = min_vocab
        # Without an LLM the decoder is our own: a single causal transformer, or a mixture of
        # transformers (one per kind of token) when config.use_mot is set. Only one of them exists.
        self.causal_decoder = None
        self.mot_decoder = None
        if self.language is None:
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
                self.assign_experts = ExpertAssignment(network_config.world_video_token_id, network_config.action_token_id)
            else:
                self.causal_decoder = DecoderTransformer(**decoder_settings)
        # The built-in decoder needs its own token table, position table and output head.
        if self.language is None:
            self.token_embedding = nn.Embedding(network_config.vocab_size, network_config.emb_dim)
            self.positional_encoding = build_positional_encoding(
                network_config.pos_encoding,
                emb_dim=network_config.emb_dim,
                head_dim=network_config.emb_dim // network_config.dec_num_heads,
                max_length=network_config.max_position_embeddings,
                theta=network_config.rope_theta,
            )
            self.lm_head = LMHead(hidden_size=network_config.emb_dim, vocab_size=network_config.vocab_size)
        # 3. Turn vision features and robot state into decoder-width tokens.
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

        # 4. Action head: ACT-style Flow Matching transformer over [chunk_size, action_dim].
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
        # Kept to reshape sampled actions back to [chunk_size, action_dim].
        # Store action shape info for reshape during sampling
        self.action_chunk_size = network_config.action_chunk_size
        self.action_dim = network_config.action_dim
        self.flow_num_ode_steps = network_config.flow_num_ode_steps

        # 5. World model: a DiT that predicts future RGB frames.
        # DiT visual prediction (future RGB, depth, optical flow)
        self.enable_visual_dit = getattr(network_config, "enable_visual_dit", True)
        if self.enable_visual_dit:
            n_pred = getattr(network_config, "num_visual_predict_frames", 1)
            self.meanflow_visual_predictor = VisualDiTPredictor(network_config, num_predict_frames=n_pred)
        else:
            self.meanflow_visual_predictor = None

    def _project_lifted(
        self,
        lift_out,
        *,
        raw_tokens: list[torch.Tensor] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project lifted BEV or 3 orthogonal tri-planes (plus optional raw 2D tokens) into VLA space."""
        metrics = dict(lift_out.metrics)
        if self.triplane_projectors is not None and lift_out.plane_tokens is not None:
            parts: list[torch.Tensor] = []
            for name in ("xy", "xz", "yz"):
                proj_n = self.triplane_projectors[name](lift_out.plane_tokens[name])
                if self.plane_type_embeddings is not None and name in self.plane_type_embeddings:
                    proj_n = proj_n + self.plane_type_embeddings[name]
                metrics[f"lifting/proj_{name}_norm"] = proj_n.detach().float().norm(dim=-1).mean()
                parts.append(proj_n)
            projected = torch.cat(parts, dim=1)
        else:
            projected = self.image_projector(lift_out.tokens)

        if self.raw_image_projector is not None and raw_tokens is not None:
            tok_list = raw_tokens if isinstance(raw_tokens, list) else [raw_tokens]
            raw_parts: list[torch.Tensor] = []
            for tok in tok_list:
                raw_proj = self.raw_image_projector(tok)
                if self.raw_image_type_embedding is not None:
                    raw_proj = raw_proj + self.raw_image_type_embedding
                raw_parts.append(raw_proj)
            raw_cat = torch.cat(raw_parts, dim=1)
            metrics["lifting/proj_2d_norm"] = raw_cat.detach().float().norm(dim=-1).mean()
            projected = torch.cat([projected, raw_cat], dim=1)

        self.last_lifting_metrics = metrics
        return projected

    def _encode_lifted_single_frame(
        self,
        img: torch.Tensor,
        intrinsics: torch.Tensor | None = None,
        cam_to_ego: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run vision encoder, spatial lifting, and optional raw 2D sharing for one ``[B, 3, H, W]`` view."""
        if self.raw_image_projector is not None:
            raw_tok, spatial = encode_features_and_spatial(self.vit_vision_encoder, img)
        else:
            raw_tok, spatial = None, encode_spatial_features(self.vit_vision_encoder, img)
        lifted = self.spatial_lifter(spatial, intrinsics=intrinsics, cam_to_ego=cam_to_ego)
        return self._project_lifted(lifted, raw_tokens=raw_tok)

    def encode_visual_context_from_past_vit(
        self, past_rgb: torch.Tensor, image_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Build spatio-temporal DiT context ``[B, T * P, emb_dim]`` without running the decoder.

        Used while rolling out predictions, where there is no prompt for the new frames. Preserves
        every frame's spatial/tri-plane tokens plus temporal frame-index embeddings so no spatial
        or temporal information is lost.
        """
        if past_rgb.dim() == 4:
            x = past_rgb.unsqueeze(1)
        else:
            x = past_rgb
        _, T, _, _, _ = x.shape
        frame_tokens: list[torch.Tensor] = []
        for t in range(T):
            if self.vlm is not None:
                proj = self.vlm.from_llm(self.vlm.encode_images(x[:, t]))
            elif self.spatial_lifter is not None:
                proj = self._encode_lifted_single_frame(x[:, t])
            else:
                feat = self.vit_vision_encoder(x[:, t])
                proj = self.image_projector(feat)
            frame_tokens.append(proj)
        return spatiotemporal_frame_context_for_visual_dit(torch.stack(frame_tokens, dim=1), image_mask)

    def _unused_image_slots(self, input_ids: torch.Tensor, num_images: int) -> torch.Tensor:
        """``[B]``: image slots each sample leaves empty.

        A batch prepends as many image slots as its longest sample needs. A shorter sample's
        empty slots sit in front of its images, so its images stay right before its text: every
        distance between its tokens is then the same as when it is run alone.
        """
        own = (input_ids == self.config.image_token_id).sum(dim=1)  # [B]
        return num_images - own

    def _image_slot_mask(self, input_ids: torch.Tensor, num_images: int) -> torch.Tensor:
        """``[B, num_images]`` bool: True for the slots that hold one of the sample's images."""
        slots = torch.arange(num_images, device=input_ids.device)  # [N]
        return slots[None] >= self._unused_image_slots(input_ids, num_images)[:, None]  # [B, N]

    def _image_prefix_mask(self, input_ids, num_prepended: int, num_images: int, dtype) -> torch.Tensor:
        """``[B, num_prepended]``: 1 on the patches of images the sample really has."""
        if num_prepended == 0:
            return input_ids.new_ones(input_ids.size(0), 0, dtype=dtype)
        valid = self._image_slot_mask(input_ids, num_images)  # [B, N]
        return valid.repeat_interleave(num_prepended // num_images, dim=1).to(dtype)  # [B, N * P]

    def _empty_prefix_length(self, input_ids, num_prepended: int, num_images: int) -> torch.Tensor | None:
        """``[B]``: tokens of empty image slots in front of each sample, or ``None`` without images."""
        if num_prepended == 0:
            return None
        return self._unused_image_slots(input_ids, num_images) * (num_prepended // num_images)

    def _embed_inputs(self, images, input_ids, states, calibration=None):
        """Steps 1-5 of :meth:`forward`: the decoder's input embeddings before positions.

        Returns ``(combined_embeds [B, N_img*P + L, W], num_prepended, N_img)`` where ``W`` is the
        decoder width (``emb_dim``, or the pretrained LLM's hidden size).
        """
        B = input_ids.size(0)
        device = input_ids.device
        network_config = self.config
        image_token_id = network_config.image_token_id
        state_token_id = network_config.state_token_id
        intr = None
        cam = None
        if calibration is not None:
            intr = calibration.get("intrinsics")
            cam = calibration.get("cam_to_ego")

        # 1. Images: encode as many frames as the prompt has <image> tokens and project them.
        num_images = (input_ids == image_token_id).sum(dim=1)  # [B]
        N_img = num_images.max().item()                        # scalar
        self.last_lifting_metrics = {}

        all_img_proj = []
        frame_lifting_metrics: list[dict[str, torch.Tensor]] = []
        if self.vlm is not None and N_img > 0:
            for i in range(N_img):
                img_i = images[:, i]                               # [B, 3, H, W]
                all_img_proj.append(self.vlm.encode_images(img_i))  # [B, tok, H_llm]
                if self.vlm.last_lifting_metrics:
                    frame_lifting_metrics.append(dict(self.vlm.last_lifting_metrics))
        elif self.spatial_lifter is not None and N_img > 0:
            n_cam = max(1, getattr(network_config, "num_cameras", 1))
            if n_cam > 1 and N_img % n_cam == 0:
                frames_per_cam = N_img // n_cam
                for t_idx in range(frames_per_cam):
                    if self.raw_image_projector is not None:
                        pairs = [
                            encode_features_and_spatial(self.vit_vision_encoder, images[:, c * frames_per_cam + t_idx])
                            for c in range(n_cam)
                        ]
                        raw_list = [tok for tok, _ in pairs]
                        cam_feats = [sp for _, sp in pairs]
                    else:
                        raw_list = None
                        cam_feats = [
                            encode_spatial_features(self.vit_vision_encoder, images[:, c * frames_per_cam + t_idx])
                            for c in range(n_cam)
                        ]
                    spatial = torch.stack(cam_feats, dim=1)        # [B, N_cam, C, H_f, W_f]
                    idx = [c * frames_per_cam + t_idx for c in range(n_cam)]
                    lift_out = self.spatial_lifter(
                                                spatial,
                                                intrinsics=None if intr is None else intr[:, idx],
                                                cam_to_ego=None if cam is None else cam[:, idx],
                                            )
                    #lift_out = self.spatial_lifter(spatial)
                    all_img_proj.append(self._project_lifted(lift_out, raw_tokens=raw_list))
                    if self.last_lifting_metrics:
                        frame_lifting_metrics.append(dict(self.last_lifting_metrics))
            else:
                for i in range(N_img):
                    all_img_proj.append(
                        self._encode_lifted_single_frame(
                            images[:, i],
                            intrinsics=None if intr is None else intr[:, i : i + 1],
                            cam_to_ego=None if cam is None else cam[:, i : i + 1],
                        )
                    )
                    if self.last_lifting_metrics:
                        frame_lifting_metrics.append(dict(self.last_lifting_metrics))
        else:
            for i in range(N_img):
                img_i = images[:, i]                               # [B, 3, H, W]
                feat_i = self.vit_vision_encoder(img_i)            # [B, num_patches, C]
                proj_i = self.image_projector(feat_i)              # [B, num_patches, emb_dim]
                all_img_proj.append(proj_i)
        self.last_lifting_metrics = _mean_lifting_metrics(frame_lifting_metrics)

        if all_img_proj:
            img_proj = torch.cat(all_img_proj, dim=1)          # [B, N_img*num_patches, width]
        else:
            width = self.language.hidden_size if self.vlm is not None else network_config.emb_dim
            img_proj = torch.empty(B, 0, width, device=device)
        num_prepended = img_proj.size(1)                       # image tokens before text
        # Move each sample's empty slots (they came last) in front of its images.
        if num_prepended and all_img_proj:
            patches = num_prepended // len(all_img_proj)
            if N_img == len(all_img_proj):
                unused = self._unused_image_slots(input_ids, N_img).tolist()
                img_proj = torch.stack([torch.roll(img_proj[b], unused[b] * patches, dims=0) for b in range(B)])

        # 2. States: encode one vector per <state> token.
        num_states = (input_ids == state_token_id).sum(dim=1)  # [B]
        N_state = num_states.max().item()                      # scalar

        all_state_embeds = []
        for i in range(N_state):
            state_i = states[:, i]                             # [B, state_dim]
            emb_i = self.state_encoder(state_i)                # [B, emb_dim]
            all_state_embeds.append(emb_i.unsqueeze(1))        # [B, 1, emb_dim]

        if all_state_embeds:
            state_embeds = torch.cat(all_state_embeds, dim=1)  # [B, N_state, emb_dim]
        else:
            state_embeds = torch.empty(B, 0, network_config.emb_dim, device=device)

        # 3. Text: look up token embeddings, then blank the <image> and <state> slots because their
        # content comes from the encoders. <halo_action> and <halo_world_video> keep their embeddings.
        special_mask = (
            (input_ids != image_token_id)
            & (input_ids != state_token_id)
        )
        if self.vlm is not None and img_proj.numel() > 0:
            # Map native VLM hidden_size tokens back to emb_dim for VisualDiTPredictor.
            pre_llm_img_proj = (
                self.vlm.from_llm(img_proj.to(self.vlm.from_llm.weight.dtype))
                if isinstance(self.vlm.from_llm, nn.Linear)
                else img_proj
            )
        else:
            pre_llm_img_proj = img_proj
        if self.language is not None:
            # LLM space: text from the LLM's embeddings; images / states projected into it.
            text_embeds = self.language.embed_text(input_ids).to(img_proj.dtype)  # [B, seq_len, H]
            if self.vlm is None:
                img_proj = self.language.project_in(img_proj)
            state_embeds = self.language.project_in(state_embeds)
        else:
            text_embeds = self.token_embedding(input_ids)            # [B, seq_len, emb_dim]
        text_embeds = text_embeds * special_mask.unsqueeze(-1)  # zero out placeholders

        # 4. Write each state embedding into its <state> slot, so states stay where the prompt put them.
        for b in range(B):
            state_positions = (input_ids[b] == state_token_id).nonzero(as_tuple=True)[0]
            for idx, pos in enumerate(state_positions):
                if idx < N_state:
                    text_embeds[b, pos] = state_embeds[b, idx]

        # 5. Put the image tokens in front of the text: [B, N_img * patches + seq_len, width].
        combined_embeds = torch.cat([img_proj, text_embeds], dim=1)
        return combined_embeds, num_prepended, N_img, pre_llm_img_proj

    # Used by the dual-system model, which reads hidden states instead of the task heads.
    # Sequence encoding for the dual-system VLA (System 2)
    @property
    def layer_width(self) -> int:
        """Width of the decoder's hidden states (``emb_dim`` or the LLM's hidden size)."""
        return self.language.hidden_size if self.language is not None else self.config.emb_dim

    def sequence_token_ids(self, input_ids: torch.Tensor, num_prefix: int, num_extra: int = 0) -> torch.Tensor:
        """Token ids aligned with the decoder sequence ``[image prefix, text/states, extra]``.

        Image slots carry the image token id and appended queries the pad id. A pretrained LLM
        whose layers read token identity (Gemma 4's per-layer embeddings) needs them alongside
        the spliced embeddings.
        """
        B = input_ids.size(0)
        parts = [input_ids.new_full((B, num_prefix), self.config.image_token_id), input_ids]
        if num_extra:
            pad = getattr(self.language.tokenizer, "pad_token_id", None) if self.language is not None else None
            parts.append(input_ids.new_full((B, num_extra), pad or 0))
        return torch.cat(parts, dim=1)

    def _run_own_decoder(self, embeddings, pad_mask, input_ids, num_prefix: int, num_extra: int = 0) -> torch.Tensor:
        """Hidden states ``[B, T, D]`` of the built-in decoder: the single transformer or the MoT."""
        if self.mot_decoder is None:
            return self.causal_decoder(embeddings, pad_mask=pad_mask, positional=self.positional_encoding)
        owner = self.assign_experts(self.sequence_token_ids(input_ids, num_prefix, num_extra))  # [B, T]
        return self.mot_decoder(embeddings, owner, pad_mask=pad_mask, positional=self.positional_encoding)

    def decoder_layers(self) -> nn.ModuleList:
        """The decoder's transformer blocks (built-in or pretrained LLM), in order."""
        if self.language is None:
            return (self.mot_decoder or self.causal_decoder).layers
        candidates = [m for n, m in self.language.llm.named_modules()
                      if isinstance(m, nn.ModuleList) and n.endswith("layers") and len(m) > 0]
        if not candidates:
            raise ModelStateError("could not locate the LLM backbone's decoder layers")
        return max(candidates, key=len)

    def encode_sequence(self, images, input_ids, attention_mask, states, *,
                        extra_embeds=None, capture_layer=None):
        """Run the vision-language decoder and return its hidden states (no task heads).

        Args:
            images, input_ids, attention_mask, states: as for :meth:`forward`.
            extra_embeds: optional ``(B, K, emb_dim)`` embeddings appended after the text
                (e.g. learnable ``<ACT>`` queries); being last, they attend to everything.
            capture_layer: optional decoder-layer index whose output is also returned.

        Returns:
            dict with ``hidden`` ``(B, T, emb_dim)`` final states, ``mask`` ``(B, T)`` (1 = real),
            ``logits`` ``(B, T, V)``, ``num_prefix`` (image tokens before the text),
            ``text_len``, ``num_extra``, ``input_embeds`` (decoder inputs before positions) and
            ``layer_hidden`` ``(B, T, layer_width)`` when ``capture_layer`` is set.
        """
        # 1. Same input embeddings and padding mask as forward().
        B, device = input_ids.size(0), input_ids.device
        combined, num_prefix, num_images, _ = self._embed_inputs(images, input_ids, states)
        prefix = self._image_prefix_mask(input_ids, num_prefix, num_images, attention_mask.dtype)
        mask = torch.cat([prefix, attention_mask], dim=1)
        # 2. Optionally append extra query tokens at the end (for example learnable <ACT> queries).
        num_extra = 0
        if extra_embeds is not None:
            extra = self.language.project_in(extra_embeds) if self.language is not None else extra_embeds
            combined = torch.cat([combined, extra.to(combined.dtype)], dim=1)
            mask = torch.cat([mask, torch.ones(B, extra.size(1), device=device, dtype=mask.dtype)], dim=1)
            num_extra = extra.size(1)
        # 3. Position information for the built-in decoder; an LLM adds its own.
        input_embeds = combined
        if self.language is None:
            combined = self.positional_encoding.encode_embeddings(combined, self._empty_prefix_length(input_ids, num_prefix, num_images))

        # 4. If a middle layer is requested, record its output with a temporary forward hook.
        captured = {}
        handle = None
        if capture_layer is not None:
            def grab(_module, _inputs, output):
                captured["h"] = output[0] if isinstance(output, tuple) else output
            handle = self.decoder_layers()[capture_layer].register_forward_hook(grab)
        # 5. Run the decoder and always remove the hook, even if it raises.
        try:
            if self.language is not None:
                logits, hidden = self.language(combined, mask, self.sequence_token_ids(input_ids, num_prefix, num_extra))
            else:
                hidden = self._run_own_decoder(combined, mask, input_ids, num_prefix, num_extra)
                logits = self.lm_head(hidden)
        finally:
            if handle is not None:
                handle.remove()
        return {
            "hidden": hidden, "mask": mask, "logits": logits, "num_prefix": num_prefix,
            "text_len": input_ids.size(1), "num_extra": num_extra, "input_embeds": input_embeds,
            "layer_hidden": captured.get("h"),
        }

    def forward(self, images, input_ids, attention_mask, states, image_mask=None, calibration=None):
        """Run one pass over images, state and text.

        The prompt marks four kinds of slots: ``<image>`` and ``<state>`` are filled with
        encoder outputs; the hidden states at ``<halo_action>`` and ``<halo_world_video>``
        are returned to condition the action head and the world model.

        Args:
            images: ``[B, N_img, 3, H, W]``.
            input_ids: ``[B, seq_len]`` token ids including the placeholders.
            attention_mask: ``[B, seq_len]``, 1 for real tokens.
            states: ``[B, N_state, state_dim]``, one per ``<state>``.
            image_mask: ``[B, N_img]``, 1 for real frames (listed first); used when pooling them for the
                world model.

        Returns:
            logits: ``[B, total_len, vocab_size]``.
            action_hiddens: ``[B, n_action, emb_dim]`` or ``None`` without ``<halo_action>``.
            visual_context_emb: ``[B, N_img * P, emb_dim]`` or ``None`` without the world model.
            world_video_query_hiddens: ``[B, n_world, emb_dim]`` or ``None``.
        """

        B = input_ids.size(0)
        device = input_ids.device
        network_config = self.config
        action_token_id = network_config.action_token_id        # e.g. 151666
        world_video_token_id = network_config.world_video_token_id  # e.g. 151668

        # Steps 1-5: build the input sequence (images, states, text).
        combined_embeds, num_prepended, N_img, pre_llm_img_proj = self._embed_inputs(
            images, input_ids, states, calibration=calibration
        )

        # 6. Positions: a learned table is added here; RoPE acts later, inside attention.
        if self.language is None:
            combined_embeds = self.positional_encoding.encode_embeddings(
                combined_embeds,
                self._empty_prefix_length(input_ids, num_prepended, N_img),
            )

        # 7. Run the decoder, ignoring padded image slots and padded text.
        prefix = self._image_prefix_mask(input_ids, num_prepended, N_img, attention_mask.dtype)
        pad_mask_full = torch.cat([prefix, attention_mask], dim=1)  # [B, total_len]

        if self.language is not None:
            # The LLM returns logits plus hidden states mapped back to emb_dim.
            logits, transformer_out = self.language(
                combined_embeds,
                pad_mask_full,
                self.sequence_token_ids(input_ids, num_prepended),
            )
        else:
            transformer_out = self._run_own_decoder(
                combined_embeds, pad_mask_full, input_ids, num_prepended
            )

        # 8. World-model context: pass only the last context_window frames' TPV + image features
        #    (never the full LLM decoder hidden-state sequence).
        visual_context_emb = None
        if self.meanflow_visual_predictor is not None and N_img >= 1 and num_prepended > 0:
            patches_per_img = num_prepended // N_img
            frame_tokens = pre_llm_img_proj.view(B, N_img, patches_per_img, -1)
            slots = self._image_slot_mask(input_ids, N_img)  # [B, N_img]
            if image_mask is not None:  # the caller's mask lists images first; move it like the slots
                unused = self._unused_image_slots(input_ids, N_img).tolist()
                shifted = torch.stack([torch.roll(image_mask[b, :N_img], unused[b]) for b in range(len(unused))])
                slots = slots & shifted.bool()
            window_size = self.meanflow_visual_predictor.context_window
            frame_tokens = frame_tokens[:, -window_size:]
            slots = slots[:, -window_size:]
            visual_context_emb = spatiotemporal_frame_context_for_visual_dit(frame_tokens, slots)

        # 9. Logits for the built-in decoder.
        if self.language is None:
            logits = self.lm_head(transformer_out)

        # 10. Collect the hidden state at every <halo_action> token; these condition the action head.
        action_mask = (input_ids == action_token_id)                # [B, seq_len]
        n_action_tokens = action_mask.sum(dim=1).max().item()  # scalar

        action_hiddens = None
        if n_action_tokens > 0:
            action_hidden_list = []
            # Positions are found in input_ids, so shift them past the image tokens.
            for b in range(B):
                action_positions = action_mask[b].nonzero(as_tuple=True)[0]  # in input_ids
                # Offset by prepended image patches to index into transformer_out
                action_positions = action_positions + num_prepended
                hiddens = transformer_out[b, action_positions]              # [n_act, emb_dim]
                # Pad samples that have fewer action tokens than the batch maximum.
                # Pad if this sample has fewer <halo_action> tokens than the batch max
                if hiddens.size(0) < n_action_tokens:
                    pad = torch.zeros(
                        n_action_tokens - hiddens.size(0), network_config.emb_dim,
                        device=device,
                    )
                    hiddens = torch.cat([hiddens, pad], dim=0)
                action_hidden_list.append(hiddens)

            action_hiddens = torch.stack(action_hidden_list, dim=0)
        else:
            if self.training and not self._warned_no_action_token:
                logger.warning(
                    "no <halo_action> token in training batch: skipping continuous flow action loss (logged once)"
                )
                self._warned_no_action_token = True

        # 11. Same again for <halo_world_video>: one query vector per frame to predict.
        world_video_mask = (input_ids == world_video_token_id)      # [B, seq_len]
        n_world_video_tokens = world_video_mask.sum(dim=1).max().item()

        world_video_query_hiddens = None
        if n_world_video_tokens > 0:
            wv_hidden_list = []
            for b in range(B):
                wv_positions = world_video_mask[b].nonzero(as_tuple=True)[0]
                wv_positions = wv_positions + num_prepended
                hiddens = transformer_out[b, wv_positions]          # [n_wv, emb_dim]
                if hiddens.size(0) < n_world_video_tokens:
                    pad = torch.zeros(
                        n_world_video_tokens - hiddens.size(0), network_config.emb_dim,
                        device=device,
                    )
                    hiddens = torch.cat([hiddens, pad], dim=0)
                wv_hidden_list.append(hiddens)

            # world_video_query_hiddens: [B, n_world_video_tokens, emb_dim]
            world_video_query_hiddens = torch.stack(wv_hidden_list, dim=0)

        return logits, action_hiddens, visual_context_emb, world_video_query_hiddens

    @torch.no_grad()
    def predict_actions_with_depth_consistency(
        self,
        past_rgb: torch.Tensor,
        action_hiddens: torch.Tensor | None,
        depth_now: torch.Tensor | None = None,
        states_now: torch.Tensor | None = None,
        consistency_scorer: nn.Module | None = None,
        visual_context_emb: torch.Tensor | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        num_trajectories: int | None = None,
        num_depth_hypotheses: int | None = None,
        num_future_frames: int = 4,
        image_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Sample candidate action trajectories and score them with predicted future depth.

        By default ``num_depth_hypotheses`` resolves from ``config.world_model_num_depth_hypotheses``
        (``1`` by default) and is broadcast across all sampled candidate trajectories inside
        ``consistency_scorer.score_trajectories(...)`` for depth-action consistency.
        """
        if action_hiddens is None:
            return {}
        n_traj = int(
            num_trajectories
            if num_trajectories is not None
            else getattr(self.config, "flow_num_trajectories", 1)
        )
        if getattr(self.config, "flow_sde_enabled", False) or n_traj > 1:
            sde_out = self.sample_actions_sde(action_hiddens, num_trajectories=n_traj)
            trajectories = sde_out["trajectories"]
            log_probs = sde_out["log_probs"]
        else:
            trajectories = self.sample_actions(action_hiddens).unsqueeze(1)
            log_probs = None

        depth_out = self.predict_n_depth_futures(
            past_rgb,
            visual_context_emb=visual_context_emb,
            num_frames=num_future_frames,
            n_hypotheses=num_depth_hypotheses,
            world_video_query_hiddens=world_video_query_hiddens,
            image_mask=image_mask,
            action_hiddens=action_hiddens,
        )
        depth_hyp = depth_out.get("depth")
        ego_motion = depth_out.get("ego_motion")

        best_index = torch.zeros(trajectories.size(0), dtype=torch.long, device=trajectories.device)
        residuals = None
        consistency_probs = None
        if (
            consistency_scorer is not None
            and depth_hyp is not None
            and depth_now is not None
            and states_now is not None
        ):
            scored = consistency_scorer.score_trajectories(
                depth_now=depth_now,
                depth_hypotheses=depth_hyp,
                action_trajectories=trajectories[:, :, 0, :, : states_now.size(-1)],
                states_now=states_now,
                ego_motion=ego_motion,
            )
            residuals = scored["residuals"]
            consistency_probs = scored["consistency_probs"]
            best_index = scored["best_index"]

        batch_idx = torch.arange(trajectories.size(0), device=trajectories.device)
        return {
            "best_actions": trajectories[batch_idx, best_index],
            "trajectories": trajectories,
            "log_probs": log_probs,
            "depth_hypotheses": depth_hyp,
            "ego_motion": ego_motion,
            "residuals": residuals,
            "consistency_probs": consistency_probs,
            "best_index": best_index,
        }


