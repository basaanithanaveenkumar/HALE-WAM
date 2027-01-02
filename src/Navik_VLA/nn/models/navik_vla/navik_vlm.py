"""Unified Vision-Language-Action + MeanFlow World-Action Model backbone."""

from __future__ import annotations

import torch
import torch.nn as nn
from loguru import logger

from Navik_VLA.core.config import NavikVLMConfig
from Navik_VLA.core.ports.port_spec import PortSpec
from Navik_VLA.core.registry import MODELS
from Navik_VLA.nn.models.navik_vla.flow_action_head_mixin import FlowActionHeadMixin
from Navik_VLA.nn.models.navik_vla.navik_vlm_decoder_init_mixin import NavikVLMDecoderInitMixin
from Navik_VLA.nn.models.navik_vla.navik_vlm_sequence_mixin import NavikVLMSequenceMixin
from Navik_VLA.nn.models.navik_vla.navik_vlm_vision_mixin import (
    NavikVLMVisionMixin,
    build_spatiotemporal_frame_context,
    mean_lifting_metrics,
)
from Navik_VLA.nn.models.navik_vla.visual_prediction_mixin import VisualPredictionMixin

_mean_lifting_metrics = mean_lifting_metrics


def pool_past_frame_embeddings_for_visual_dit(
    frame_stack: torch.Tensor,
    image_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Average the per-frame embeddings of the input frames: the world model's visual context.

    Args:
        frame_stack: ``[B, N, emb_dim]``, one pooled embedding per input frame.
        image_mask: ``[B, N]`` (or longer), 1 for real frames. ``None`` means all are real.

    Returns:
        ``[B, emb_dim]``; zeros for a sample without any real frame.
    """
    B, N, _ = frame_stack.shape
    if image_mask is not None:
        mask = image_mask[:, :N].to(device=frame_stack.device, dtype=frame_stack.dtype)  # [B, N]
    else:
        mask = frame_stack.new_ones(B, N)  # [B, N]
    count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
    return (frame_stack * mask.unsqueeze(-1)).sum(dim=1) / count  # [B, emb_dim]


def spatiotemporal_frame_context_for_visual_dit(
    frame_tokens: torch.Tensor,
    image_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Preserve all spatial and temporal frame tokens ``[B, N * P, D]`` for DiT cross-attention."""
    return build_spatiotemporal_frame_context(frame_tokens, image_mask)


def _gather_query_hiddens(
    transformer_out: torch.Tensor,
    token_mask: torch.Tensor,
    num_prepended: int,
    emb_dim: int,
) -> torch.Tensor | None:
    """Gather decoder hidden states at masked placeholder positions, zero-padded to batch max."""
    B = token_mask.size(0)
    n_tokens = token_mask.sum(dim=1).max().item()
    if n_tokens == 0:
        return None
    hidden_list: list[torch.Tensor] = []
    for b in range(B):
        positions = token_mask[b].nonzero(as_tuple=True)[0] + num_prepended
        hiddens = transformer_out[b, positions]  # [n_found, emb_dim]
        if hiddens.size(0) < n_tokens:
            pad = torch.zeros(n_tokens - hiddens.size(0), emb_dim, device=token_mask.device)
            hiddens = torch.cat([hiddens, pad], dim=0)  # [n_tokens, emb_dim]
        hidden_list.append(hiddens)
    return torch.stack(hidden_list, dim=0)  # [B, n_tokens, emb_dim]


@MODELS.register_module(name="navik_vlm")
class NavikVLM(
    NavikVLMDecoderInitMixin,
    NavikVLMVisionMixin,
    NavikVLMSequenceMixin,
    VisualPredictionMixin,
    FlowActionHeadMixin,
    nn.Module,
):
    """Unified Vision-Language-Action + MeanFlow World-Action Model backbone."""

    input_ports = (
        PortSpec("images", ("...", "C", "H", "W"), "floating"),
        PortSpec("input_ids", ("B", "S"), "int64"),
        PortSpec("attention_mask", ("B", "S"), "int64"),
        PortSpec("states", ("...", "S_dim"), "floating"),
        PortSpec("image_mask", ("B", "N_img"), "floating", optional=True),
    )
    output_ports = (
        PortSpec("logits", ("B", "T_all", "V"), "floating"),
        PortSpec("action_hiddens", ("B", "N_act", "D"), "floating", optional=True),
        PortSpec("visual_context_emb", ("B", "N_vis", "D"), "floating", optional=True),
        PortSpec("world_video_query_hiddens", ("B", "N_wv", "D"), "floating", optional=True),
    )

    def __init__(self, config: NavikVLMConfig | None = None, **kwargs):
        super().__init__()
        if config is None:
            config = NavikVLMConfig(**kwargs)
        self.config = config
        self.last_lifting_metrics: dict[str, torch.Tensor] = {}

        # Initialize submodules in identical order to preserve RNG state and state_dict keys.
        raw_vision_dim = self._init_vision_and_language(config)
        self._init_decoder(config)
        self._init_projectors_and_state(config, raw_vision_dim)
        self._init_action_and_world_heads(config)

    def forward(self, images, input_ids, attention_mask, states, image_mask=None, calibration=None):
        """Run one pass over images, state and text.

        Returns:
            logits: ``[B, total_len, vocab_size]``.
            action_hiddens: ``[B, n_action, emb_dim]`` or ``None`` without ``<halo_action>``.
            visual_context_emb: ``[B, N_img * P, emb_dim]`` or ``None`` without the world model.
            world_video_query_hiddens: ``[B, n_world, emb_dim]`` or ``None``.
        """
        B = input_ids.size(0)
        network_config = self.config
        action_token_id = network_config.action_token_id
        world_video_token_id = network_config.world_video_token_id

        # 1. Build input embeddings (images, states, text).
        combined_embeds, num_prepended, N_img, pre_llm_img_proj = self._embed_inputs(
            images, input_ids, states, calibration=calibration
        )

        # 2. Positions for the built-in decoder (LLMs apply their own).
        if self.language is None:
            combined_embeds = self.positional_encoding.encode_embeddings(
                combined_embeds,
                self._empty_prefix_length(input_ids, num_prepended, N_img),
            )

        # 3. Run decoder with combined image-prefix + text attention mask.
        prefix = self._image_prefix_mask(input_ids, num_prepended, N_img, attention_mask.dtype)  # [B, P_img]
        pad_mask_full = torch.cat([prefix, attention_mask], dim=1)  # [B, total_len]
        if self.language is not None:
            logits, transformer_out = self.language(
                combined_embeds,
                pad_mask_full,
                self.sequence_token_ids(input_ids, num_prepended),
            )
        else:
            transformer_out = self._run_own_decoder(
                combined_embeds, pad_mask_full, input_ids, num_prepended
            )

        # 4. World-model context: last context_window frames of pre-LLM visual tokens.
        visual_context_emb = None
        if self.meanflow_visual_predictor is not None and N_img >= 1 and num_prepended > 0:
            patches_per_img = num_prepended // N_img
            frame_tokens = pre_llm_img_proj.view(B, N_img, patches_per_img, -1)  # [B, N_img, P, D]
            slots = self._image_slot_mask(input_ids, N_img)  # [B, N_img]
            if image_mask is not None:
                unused = self._unused_image_slots(input_ids, N_img).tolist()
                shifted = torch.stack([torch.roll(image_mask[b, :N_img], unused[b]) for b in range(len(unused))])
                slots = slots & shifted.bool()
            window_size = self.meanflow_visual_predictor.context_window
            visual_context_emb = spatiotemporal_frame_context_for_visual_dit(
                frame_tokens[:, -window_size:], slots[:, -window_size:]
            )

        # 5. Output logits for built-in decoder.
        if self.language is None:
            logits = self.lm_head(transformer_out)  # [B, total_len, vocab_size]

        # 6. Gather <halo_action> and <halo_world_video> hidden states.
        action_mask = input_ids == action_token_id  # [B, seq_len]
        action_hiddens = _gather_query_hiddens(
            transformer_out, action_mask, num_prepended, network_config.emb_dim
        )
        if action_hiddens is None and self.training and not self._warned_no_action_token:
            logger.warning(
                "no <halo_action> token in training batch: skipping continuous flow action loss (logged once)"
            )
            self._warned_no_action_token = True

        world_video_mask = input_ids == world_video_token_id  # [B, seq_len]
        world_video_query_hiddens = _gather_query_hiddens(
            transformer_out, world_video_mask, num_prepended, network_config.emb_dim
        )
        return logits, action_hiddens, visual_context_emb, world_video_query_hiddens
