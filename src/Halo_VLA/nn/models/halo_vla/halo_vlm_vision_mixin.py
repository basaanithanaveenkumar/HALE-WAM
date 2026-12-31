"""Vision encoding, spatial lifting projection, and input-embedding splicing for HaloVLM."""

from __future__ import annotations

import torch
import torch.nn as nn

from Halo_VLA.nn.models.vision_encoders import (
    encode_features_and_spatial,
    encode_spatial_features,
)
from Halo_VLA.nn.models.visual_prediction.rgb_frame_predictor import _frame_pos_embedding


def mean_lifting_metrics(frame_metrics: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Average per-frame lifting diagnostics across every frame in a multi-frame batch."""
    if not frame_metrics:
        return {}
    keys = frame_metrics[0].keys()
    return {k: torch.stack([m[k] for m in frame_metrics if k in m]).mean() for k in keys}


def build_spatiotemporal_frame_context(
    frame_tokens: torch.Tensor,
    image_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Preserve all spatial and temporal frame tokens ``[B, N * P, D]`` for DiT cross-attention."""
    B, N, P, D = frame_tokens.shape
    frame_ids = torch.arange(N, device=frame_tokens.device)
    t_pos = _frame_pos_embedding(frame_ids, D).to(dtype=frame_tokens.dtype).view(1, N, 1, D)
    seq = frame_tokens + t_pos  # [B, N, P, D]
    if image_mask is not None:
        mask = image_mask[:, :N].to(device=frame_tokens.device, dtype=frame_tokens.dtype)  # [B, N]
        seq = seq * mask.view(B, N, 1, 1)  # [B, N, P, D]
    return seq.reshape(B, N * P, D)  # [B, N * P, D]


class HaloVLMVisionMixin:
    """Vision encoding, spatial-lifting projection, slot masks, and input splicing for HaloVLM.

    Mixed into :class:`HaloVLM`; relies on the attributes its ``__init__`` sets.
    """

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
                proj_n = self.triplane_projectors[name](lift_out.plane_tokens[name])  # [B, P, emb_dim]
                if self.plane_type_embeddings is not None and name in self.plane_type_embeddings:
                    proj_n = proj_n + self.plane_type_embeddings[name]  # [B, P, emb_dim]
                metrics[f"lifting/proj_{name}_norm"] = proj_n.detach().float().norm(dim=-1).mean()
                parts.append(proj_n)
            projected = torch.cat(parts, dim=1)  # [B, 3 * P, emb_dim]
        else:
            projected = self.image_projector(lift_out.tokens)  # [B, P, emb_dim]

        if self.raw_image_projector is not None and raw_tokens is not None:
            tok_list = raw_tokens if isinstance(raw_tokens, list) else [raw_tokens]
            raw_parts: list[torch.Tensor] = []
            for tok in tok_list:
                raw_proj = self.raw_image_projector(tok)  # [B, P_raw, emb_dim]
                if self.raw_image_type_embedding is not None:
                    raw_proj = raw_proj + self.raw_image_type_embedding  # [B, P_raw, emb_dim]
                raw_parts.append(raw_proj)
            raw_cat = torch.cat(raw_parts, dim=1)  # [B, sum(P_raw), emb_dim]
            metrics["lifting/proj_2d_norm"] = raw_cat.detach().float().norm(dim=-1).mean()
            projected = torch.cat([projected, raw_cat], dim=1)  # [B, P_all, emb_dim]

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
        """Build spatio-temporal DiT context ``[B, T * P, emb_dim]`` without running the decoder."""
        x = past_rgb.unsqueeze(1) if past_rgb.dim() == 4 else past_rgb  # [B, T, 3, H, W]
        _, T, _, _, _ = x.shape
        frame_tokens: list[torch.Tensor] = []
        for t in range(T):
            if self.vlm is not None:
                proj = self.vlm.from_llm(self.vlm.encode_images(x[:, t]))  # [B, P, emb_dim]
            elif self.spatial_lifter is not None:
                proj = self._encode_lifted_single_frame(x[:, t])  # [B, P, emb_dim]
            else:
                feat = self.vit_vision_encoder(x[:, t])  # [B, P, C]
                proj = self.image_projector(feat)  # [B, P, emb_dim]
            frame_tokens.append(proj)
        return build_spatiotemporal_frame_context(torch.stack(frame_tokens, dim=1), image_mask)

    def _unused_image_slots(self, input_ids: torch.Tensor, num_images: int) -> torch.Tensor:
        """``[B]``: image slots each sample leaves empty at the front of the batch."""
        own = (input_ids == self.config.image_token_id).sum(dim=1)  # [B]
        return num_images - own  # [B]

    def _image_slot_mask(self, input_ids: torch.Tensor, num_images: int) -> torch.Tensor:
        """``[B, num_images]`` bool: True for slots holding one of the sample's images."""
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

    def _encode_image_prefix(
        self, images: torch.Tensor, num_images: int, intr: torch.Tensor | None, cam: torch.Tensor | None
    ) -> list[torch.Tensor]:
        """Encode ``num_images`` frames into projected token chunks using VLM, lifter, or ViT."""
        all_img_proj: list[torch.Tensor] = []
        frame_lifting_metrics: list[dict[str, torch.Tensor]] = []
        if self.vlm is not None and num_images > 0:
            for i in range(num_images):
                all_img_proj.append(self.vlm.encode_images(images[:, i]))  # [B, tok, H_llm]
                if self.vlm.last_lifting_metrics:
                    frame_lifting_metrics.append(dict(self.vlm.last_lifting_metrics))
        elif self.spatial_lifter is not None and num_images > 0:
            n_cam = max(1, getattr(self.config, "num_cameras", 1))
            if n_cam > 1 and num_images % n_cam == 0:
                frames_per_cam = num_images // n_cam
                for t_idx in range(frames_per_cam):
                    idx = [c * frames_per_cam + t_idx for c in range(n_cam)]
                    if self.raw_image_projector is not None:
                        pairs = [encode_features_and_spatial(self.vit_vision_encoder, images[:, j]) for j in idx]
                        raw_list = [tok for tok, _ in pairs]
                        cam_feats = [sp for _, sp in pairs]
                    else:
                        raw_list = None
                        cam_feats = [encode_spatial_features(self.vit_vision_encoder, images[:, j]) for j in idx]
                    spatial = torch.stack(cam_feats, dim=1)  # [B, N_cam, C, H_f, W_f]
                    lift_out = self.spatial_lifter(
                        spatial,
                        intrinsics=None if intr is None else intr[:, idx],
                        cam_to_ego=None if cam is None else cam[:, idx],
                    )
                    all_img_proj.append(self._project_lifted(lift_out, raw_tokens=raw_list))
                    if self.last_lifting_metrics:
                        frame_lifting_metrics.append(dict(self.last_lifting_metrics))
            else:
                for i in range(num_images):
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
            for i in range(num_images):
                feat_i = self.vit_vision_encoder(images[:, i])  # [B, num_patches, C]
                all_img_proj.append(self.image_projector(feat_i))  # [B, num_patches, emb_dim]
        self.last_lifting_metrics = mean_lifting_metrics(frame_lifting_metrics)
        return all_img_proj

    def _embed_inputs(self, images, input_ids, states, calibration=None):
        """Build decoder input embeddings ``[B, N_img*P + L, W]`` before positional encoding."""
        B, device = input_ids.size(0), input_ids.device
        network_config = self.config
        image_token_id = network_config.image_token_id
        state_token_id = network_config.state_token_id
        intr = calibration.get("intrinsics") if calibration is not None else None
        cam = calibration.get("cam_to_ego") if calibration is not None else None

        # 1. Images: encode and shift empty batch slots in front of each sample's frames.
        N_img = (input_ids == image_token_id).sum(dim=1).max().item()
        self.last_lifting_metrics = {}
        all_img_proj = self._encode_image_prefix(images, N_img, intr, cam)
        if all_img_proj:
            img_proj = torch.cat(all_img_proj, dim=1)  # [B, N_img*num_patches, width]
        else:
            width = self.language.hidden_size if self.vlm is not None else network_config.emb_dim
            img_proj = torch.empty(B, 0, width, device=device)
        num_prepended = img_proj.size(1)
        if num_prepended and all_img_proj:
            patches = num_prepended // len(all_img_proj)
            if N_img == len(all_img_proj):
                unused = self._unused_image_slots(input_ids, N_img).tolist()
                img_proj = torch.stack([torch.roll(img_proj[b], unused[b] * patches, dims=0) for b in range(B)])

        # 2. States: encode one vector per <state> token.
        N_state = (input_ids == state_token_id).sum(dim=1).max().item()
        all_state_embeds = [self.state_encoder(states[:, i]).unsqueeze(1) for i in range(N_state)]
        state_embeds = (
            torch.cat(all_state_embeds, dim=1)  # [B, N_state, emb_dim]
            if all_state_embeds
            else torch.empty(B, 0, network_config.emb_dim, device=device)
        )

        # 3. Text: embed and zero out <image>/<state> placeholder slots.
        special_mask = (input_ids != image_token_id) & (input_ids != state_token_id)
        if self.vlm is not None and img_proj.numel() > 0:
            pre_llm_img_proj = (
                self.vlm.from_llm(img_proj.to(self.vlm.from_llm.weight.dtype))
                if isinstance(self.vlm.from_llm, nn.Linear)
                else img_proj
            )
        else:
            pre_llm_img_proj = img_proj
        if self.language is not None:
            text_embeds = self.language.embed_text(input_ids).to(img_proj.dtype)  # [B, seq_len, H]
            if self.vlm is None:
                img_proj = self.language.project_in(img_proj)
            state_embeds = self.language.project_in(state_embeds)
        else:
            text_embeds = self.token_embedding(input_ids)  # [B, seq_len, emb_dim]
        text_embeds = text_embeds * special_mask.unsqueeze(-1)  # [B, seq_len, width]

        # 4. Splice state embeddings into their exact <state> positions.
        for b in range(B):
            state_positions = (input_ids[b] == state_token_id).nonzero(as_tuple=True)[0]
            for idx, pos in enumerate(state_positions):
                if idx < N_state:
                    text_embeds[b, pos] = state_embeds[b, idx]

        # 5. Prepend image prefix before text tokens.
        combined_embeds = torch.cat([img_proj, text_embeds], dim=1)  # [B, N_img*P + seq_len, width]
        return combined_embeds, num_prepended, N_img, pre_llm_img_proj
