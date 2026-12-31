"""Conditioning, spatial prior, and MeanFlow velocity closures for RGBFramePredictor."""

from __future__ import annotations

import math

import torch

from Halo_VLA.nn.models.visual_prediction.mean_flow import PairVelocityFn, VelocityFn


def frame_pos_embedding(frame_indices: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding for integer frame indices ``[N]`` -> ``[N, dim]``."""
    half = dim // 2
    freqs = torch.exp(
        -torch.arange(half, dtype=torch.float32, device=frame_indices.device)
        * (math.log(10000.0) / max(half - 1, 1))
    )
    angles = frame_indices.float().unsqueeze(1) * freqs.unsqueeze(0)  # [N, half]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # [N, dim]


class RGBPredictorConditioningMixin:
    """Per-frame queries, cross-attention conditioning, spatial priors, and velocity closures.

    Mixed into :class:`RGBFramePredictor`; relies on the attributes its ``__init__`` sets.
    """

    def _build_frame_queries(
        self,
        batch_size: int,
        num_frames: int,
        frame_offset: int,
        world_video_query_hiddens: torch.Tensor | None,
    ) -> torch.Tensor:
        """Select per-frame conditioning queries ``[B, num_frames, D]``."""
        if world_video_query_hiddens is None:
            token_end = min(frame_offset + num_frames, self.num_predict_frames)
            return (
                self.world_action_tokens[frame_offset:token_end]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )

        query_count = min(num_frames, world_video_query_hiddens.size(1))
        if (
            self.num_world_tokens_per_frame > 1
            and world_video_query_hiddens.size(1) >= num_frames * self.num_world_tokens_per_frame
        ):
            raw_q = world_video_query_hiddens[:, : num_frames * self.num_world_tokens_per_frame]
            hiddens = raw_q.view(batch_size, num_frames, self.num_world_tokens_per_frame, -1).mean(dim=2)
            query_count = num_frames
        else:
            hiddens = world_video_query_hiddens[:, :query_count]
        has_token = (hiddens != 0).any(dim=-1, keepdim=True)
        learned = self.world_action_tokens[frame_offset : frame_offset + query_count].unsqueeze(0)
        queries = torch.where(has_token, self.wv_query_proj(hiddens), learned.to(hiddens.dtype))
        if query_count < num_frames:
            pad_start = frame_offset + query_count
            pad_end = min(frame_offset + num_frames, self.num_predict_frames)
            pad_tokens = (
                self.world_action_tokens[pad_start:pad_end]
                .unsqueeze(0)
                .expand(batch_size, -1, -1)
            )
            queries = torch.cat([queries, pad_tokens], dim=1)  # [B, num_frames, D]
        return queries

    def _create_all_frame_contexts(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        world_video_query_hiddens: torch.Tensor | None = None,
        frame_offset: int = 0,
        per_frame_contexts: torch.Tensor | None = None,
        cfg_drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build conditioning vectors ``[B * num_frames, emb_dim]`` in one batched call."""
        batch_size = text_emb.size(0)
        queries = self._build_frame_queries(
            batch_size, num_frames, frame_offset, world_video_query_hiddens
        )  # [B, num_frames, D]
        flattened_batch = batch_size * num_frames
        queries_flat = queries.reshape(flattened_batch, 1, -1)  # [B*F, 1, D]

        if per_frame_contexts is not None:
            seq_len = per_frame_contexts.size(2)
            text_flat = per_frame_contexts[:, :num_frames].reshape(flattened_batch, seq_len, -1)
        else:
            text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb
            seq_len = text_seq.size(1)
            text_flat = (
                text_seq.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, seq_len, -1)
            )

        attn_out, _ = self.text_action_cross_attn(
            queries_flat, text_flat, text_flat, need_weights=False
        )
        refined = self.cross_attn_norm(attn_out.squeeze(1) + queries_flat.squeeze(1))  # [B*F, D]
        condition = self.proj_norm(refined + self.cross_attn_proj(refined))  # [B*F, D]

        frame_ids = torch.arange(num_frames, device=condition.device) + frame_offset
        pos_emb = frame_pos_embedding(frame_ids, condition.size(-1))  # [F, D]
        pos_emb = pos_emb.unsqueeze(0).expand(batch_size, -1, -1).reshape(flattened_batch, -1)
        condition = condition + self.frame_pos_proj(pos_emb)  # [B*F, D]

        if cfg_drop_mask is not None:
            drop_flat = cfg_drop_mask.unsqueeze(1).expand(-1, num_frames).reshape(flattened_batch)
            null_vec = self.cfg_null_context.to(condition.dtype).unsqueeze(0).expand(
                flattened_batch, -1
            )
            condition = torch.where(drop_flat.unsqueeze(1), null_vec, condition)
        return condition

    def _build_spatial_action_tokens(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        *,
        per_frame_contexts: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Assemble unpooled spatial + action tokens ``[B * num_frames, L_ctx, emb_dim]``."""
        batch_size = text_emb.size(0)
        flattened_batch = batch_size * num_frames
        if per_frame_contexts is not None:
            seq = per_frame_contexts[:, :num_frames].reshape(
                flattened_batch, per_frame_contexts.size(2), -1
            )
        else:
            text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb
            seq = (
                text_seq.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, text_seq.size(1), -1)
            )
        if action_hiddens is not None and action_hiddens.numel() > 0:
            act_seq = (
                action_hiddens.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, action_hiddens.size(1), -1)
            )
            seq = torch.cat([seq, act_seq.to(seq.dtype)], dim=1)  # [B*F, L_ctx + L_act, D]
        return seq

    def build_spatial_prior(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        height: int,
        width: int,
        *,
        per_frame_contexts: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Predict spatial bridge prior mean ``[B * num_frames, C, H, W]`` or ``None``."""
        if self.prior_head is None:
            return None
        batch_size = text_emb.size(0)
        flattened_batch = batch_size * num_frames
        if per_frame_contexts is not None:
            tok = per_frame_contexts[:, :num_frames].reshape(
                flattened_batch, per_frame_contexts.size(2), -1
            )
        else:
            text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb
            tok = (
                text_seq.unsqueeze(1)
                .expand(-1, num_frames, -1, -1)
                .reshape(flattened_batch, text_seq.size(1), -1)
            )
        return self.prior_head(tok, height, width)  # [B*F, C, H, W]

    def velocity_fn(
        self,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        highway_frames: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
        repa_capture: dict[str, torch.Tensor] | None = None,
    ) -> VelocityFn:
        """Return ``u(z, r, t)`` for fixed conditioning ``cond [N, emb_dim]``."""

        def velocity(z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            want_repa = (
                repa_capture is not None
                and self.dit_rgb.repa_projector is not None
                and torch.is_grad_enabled()
                and not torch._C._functorch.is_functorch_wrapped_tensor(z)
            )
            out = self.dit_rgb(
                z,
                r,
                cond.to(z.dtype),
                interval=t - r,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
                return_repa=want_repa,
            )
            if want_repa and isinstance(out, tuple):
                conditional, repa_feat = out
                repa_capture["feat"] = repa_feat
            else:
                conditional = out
            if cond_null is None or guidance_scale <= 1.0:
                return conditional
            unconditional = self.dit_rgb(
                z,
                r,
                cond_null.to(z.dtype),
                interval=t - r,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            return unconditional + guidance_scale * (conditional - unconditional)

        return velocity

    def pair_velocity_fn(
        self,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        highway_frames: torch.Tensor | None = None,
        context_tokens: torch.Tensor | None = None,
        num_frames: int = 1,
    ) -> PairVelocityFn:
        """Return joint ``u(z_spatial, z_dino, r, t) -> (u_spatial, u_dino)``."""

        def velocity(
            z_s: torch.Tensor, z_d: torch.Tensor, r: torch.Tensor, t: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            cond_s, cond_d = self.dit_rgb(
                z_s,
                r,
                cond.to(z_s.dtype),
                interval=t - r,
                x_dino=z_d,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            if cond_null is None or guidance_scale <= 1.0:
                return cond_s, cond_d
            unc_s, unc_d = self.dit_rgb(
                z_s,
                r,
                cond_null.to(z_s.dtype),
                interval=t - r,
                x_dino=z_d,
                x_highway=highway_frames,
                context_tokens=context_tokens,
                num_frames=num_frames,
            )
            return (
                unc_s + guidance_scale * (cond_s - unc_s),
                unc_d + guidance_scale * (cond_d - unc_d),
            )

        return velocity
