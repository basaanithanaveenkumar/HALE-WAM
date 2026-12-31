"""Autoregressive and multi-hypothesis sampling mixin for RGBFramePredictor."""

from __future__ import annotations

from collections.abc import Callable

import torch


class RGBPredictorSamplingMixin:
    """MeanFlow future-frame sampling (single-pass, autoregressive, and N-hypothesis).

    Mixed into :class:`RGBFramePredictor`; relies on the attributes its ``__init__`` sets.
    """

    def _sample_dino_latent_flow(
        self,
        batch_size: int,
        frame_count: int,
        height: int,
        width: int,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None,
        context_tokens: torch.Tensor | None,
        guidance_scale: float,
        step_count: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample PCA-compressed DINOv2 latent trajectories via MeanFlow."""
        assert self.dino_pca is not None
        rows, cols = self._dino_latent_grid_side(height, width)
        eff_frames = max(1, frame_count // self.dino_pca.temporal_stack)
        latent_ch = self.dino_pca.out_channels
        dino_noise = torch.randn(batch_size * eff_frames, latent_ch, rows, cols, device=device)
        cond_lat = cond.reshape(batch_size, frame_count, -1)[:, :eff_frames].reshape(batch_size * eff_frames, -1)
        ctx_lat = (
            context_tokens.reshape(batch_size, frame_count, context_tokens.size(1), -1)[:, :eff_frames].reshape(
                batch_size * eff_frames, context_tokens.size(1), -1
            )
            if context_tokens is not None
            else None
        )
        latents = self.mean_flow.sample(
            self.velocity_fn(cond_lat, cond_null, guidance_scale, context_tokens=ctx_lat, num_frames=eff_frames),
            dino_noise,
            step_count,
        )
        return latents.view(batch_size, eff_frames, latent_ch, rows, cols)

    def _run_spatial_sample(
        self,
        count: int,
        frame_count: int,
        height: int,
        width: int,
        cond: torch.Tensor,
        cond_null: torch.Tensor | None,
        context_tokens: torch.Tensor | None,
        highway_frames: torch.Tensor | None,
        noise: torch.Tensor | None,
        guidance_scale: float,
        step_count: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Run MeanFlow sampling in DINO-latent-decoder, joint DINO-flow, or pixel/geometry mode."""
        if self.uses_dino_latent_dit:
            rows, cols = self._dino_latent_grid_side(height, width)
            dino_noise = torch.randn(count, self.targets.dino_dim, rows, cols, device=device)
            dino_latents = self.mean_flow.sample(
                self.velocity_fn(cond, cond_null, guidance_scale, context_tokens=context_tokens, num_frames=frame_count),
                dino_noise,
                step_count,
            )
            assert self.dino_pixel_decoder is not None
            return self.dino_pixel_decoder(dino_latents, height=height, width=width, present_frame=highway_frames)
        if self.uses_joint_dino_flow:
            p_count = (height // self.dit_rgb.patch_size) * (width // self.dit_rgb.patch_size)
            dino_noise = torch.randn(count, p_count, self.targets.dino_dim, device=device)
            frames, _ = self.mean_flow.sample_pair(
                self.pair_velocity_fn(
                    cond, cond_null, guidance_scale,
                    highway_frames=highway_frames, context_tokens=context_tokens, num_frames=frame_count,
                ),
                noise,
                dino_noise,
                step_count,
            )
            return frames
        return self.mean_flow.sample(
            self.velocity_fn(
                cond, cond_null, guidance_scale,
                highway_frames=highway_frames, context_tokens=context_tokens, num_frames=frame_count,
            ),
            noise,
            step_count,
        )

    @torch.no_grad()
    def predict_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        frame_offset: int = 0,
        guidance_scale: float = 1.0,
        frame_encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        present_frame: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Generate future frames autoregressively with a sliding window of ``context_window`` frames."""
        frame_count = min(num_frames, self.num_predict_frames)
        step_count = num_steps or self.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = self.rgb_channels + self.geometry_channels
        wants_highway = present_frame is not None and (
            self.dit_rgb.spatial_highway_embed is not None
            or self.dino_pixel_decoder is not None
            or self.motion_loss is not None
        )
        highway_flat = (
            present_frame[:, None].expand(-1, frame_count, -1, -1, -1).reshape(
                batch_size * frame_count, present_frame.size(1), present_frame.size(2), present_frame.size(3)
            )
            if wants_highway
            else None
        )

        if frame_encoder is None or frame_count == 1:
            cond = self._create_all_frame_contexts(
                text_emb, frame_count, world_video_query_hiddens, frame_offset=frame_offset
            )
            cond_null = (
                self._create_all_frame_contexts(
                    text_emb, frame_count, world_video_query_hiddens, frame_offset=frame_offset,
                    cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
                )
                if guidance_scale > 1.0
                else None
            )
            context_tokens = self._build_spatial_action_tokens(
                text_emb, frame_count, action_hiddens=action_hiddens
            )
            if self.uses_dino_latent_flow:
                return self._sample_dino_latent_flow(
                    batch_size, frame_count, height, width, cond, cond_null,
                    context_tokens, guidance_scale, step_count, text_emb.device,
                )
            x_prior = self.build_spatial_prior(text_emb, frame_count, height, width)
            noise = self.mean_flow.draw_initial_noise(
                (batch_size * frame_count, out_channels, height, width),
                text_emb.device, x_prior=x_prior, prior_std=self.prior_std,
            )
            frames = self._run_spatial_sample(
                batch_size * frame_count, frame_count, height, width, cond, cond_null,
                context_tokens, highway_flat, noise, guidance_scale, step_count, text_emb.device,
            )
            return frames.view(batch_size, frame_count, out_channels, height, width)

        window_emb = text_emb
        tokens_per_frame: int | None = None
        generated: list[torch.Tensor] = []
        highway_step = (
            present_frame
            if present_frame is not None
            and (self.dit_rgb.spatial_highway_embed is not None or self.dino_pixel_decoder is not None)
            else None
        )
        for step_idx in range(frame_count):
            wv_step = (
                world_video_query_hiddens[:, step_idx : step_idx + 1]
                if world_video_query_hiddens is not None and step_idx < world_video_query_hiddens.size(1)
                else None
            )
            cond = self._create_all_frame_contexts(
                window_emb, 1, wv_step, frame_offset=frame_offset + step_idx
            )
            cond_null = (
                self._create_all_frame_contexts(
                    window_emb, 1, wv_step, frame_offset=frame_offset + step_idx,
                    cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
                )
                if guidance_scale > 1.0
                else None
            )
            context_tokens = self._build_spatial_action_tokens(window_emb, 1, action_hiddens=action_hiddens)
            if self.uses_dino_latent_flow:
                return self._sample_dino_latent_flow(
                    batch_size, frame_count, height, width, cond, cond_null,
                    context_tokens, guidance_scale, step_count, text_emb.device,
                )
            x_prior = self.build_spatial_prior(window_emb, 1, height, width)
            noise = self.mean_flow.draw_initial_noise(
                (batch_size, out_channels, height, width),
                text_emb.device, x_prior=x_prior, prior_std=self.prior_std,
            )
            pred = self._run_spatial_sample(
                batch_size, 1, height, width, cond, cond_null,
                context_tokens, highway_step, noise, guidance_scale, step_count, text_emb.device,
            )
            generated.append(pred)
            if step_idx + 1 < frame_count and self.targets.has_rgb:
                next_tokens = frame_encoder(pred[:, : self.rgb_channels])
                if tokens_per_frame is None:
                    tokens_per_frame = next_tokens.size(1)
                window_emb = torch.cat([window_emb, next_tokens], dim=1)[:, -(self.context_window * tokens_per_frame) :]
        return torch.stack(generated, dim=1)

    @torch.no_grad()
    def predict_n_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        n_hypotheses: int = 1,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        frame_offset: int = 0,
        guidance_scale: float = 1.0,
        present_frame: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``n_hypotheses`` stochastic world-model futures ``[B, N, F, C, H, W]``."""
        frame_count = min(num_frames, self.num_predict_frames)
        step_count = num_steps or self.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = self.rgb_channels + self.geometry_channels

        highway_rep = None
        if present_frame is not None and (
            self.dit_rgb.spatial_highway_embed is not None or self.dino_pixel_decoder is not None
        ):
            hw = present_frame[:, None, None].expand(-1, n_hypotheses, frame_count, -1, -1, -1)
            highway_rep = hw.reshape(batch_size * n_hypotheses * frame_count, hw.size(3), hw.size(4), hw.size(5))

        cond = self._create_all_frame_contexts(
            text_emb, frame_count, world_video_query_hiddens, frame_offset=frame_offset
        )
        cond_rep = (
            cond.view(batch_size, frame_count, -1).unsqueeze(1)
            .expand(batch_size, n_hypotheses, frame_count, -1)
            .reshape(batch_size * n_hypotheses * frame_count, -1)
        )
        cond_null = None
        if guidance_scale > 1.0:
            cnull = self._create_all_frame_contexts(
                text_emb, frame_count, world_video_query_hiddens, frame_offset=frame_offset,
                cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
            )
            cond_null = (
                cnull.view(batch_size, frame_count, -1).unsqueeze(1)
                .expand(batch_size, n_hypotheses, frame_count, -1)
                .reshape(batch_size * n_hypotheses * frame_count, -1)
            )
        ctx_tokens = self._build_spatial_action_tokens(text_emb, frame_count, action_hiddens=action_hiddens)
        ctx_rep = (
            ctx_tokens.view(batch_size, frame_count, ctx_tokens.size(1), -1).unsqueeze(1)
            .expand(batch_size, n_hypotheses, frame_count, -1, -1)
            .reshape(batch_size * n_hypotheses * frame_count, ctx_tokens.size(1), -1)
        )
        x_prior_base = self.build_spatial_prior(text_emb, frame_count, height, width)
        x_prior_rep = (
            x_prior_base.view(batch_size, 1, frame_count, out_channels, height, width)
            .expand(batch_size, n_hypotheses, frame_count, out_channels, height, width)
            .reshape(batch_size * n_hypotheses * frame_count, out_channels, height, width)
            if x_prior_base is not None
            else None
        )
        noise = self.mean_flow.draw_initial_noise(
            (batch_size * n_hypotheses * frame_count, out_channels, height, width),
            text_emb.device, x_prior=x_prior_rep, prior_std=self.prior_std,
        )
        frames = self._run_spatial_sample(
            batch_size * n_hypotheses * frame_count, frame_count, height, width,
            cond_rep, cond_null, ctx_rep, highway_rep, noise, guidance_scale, step_count, text_emb.device,
        )
        result: dict[str, torch.Tensor] = {
            "frames": frames.view(batch_size, n_hypotheses, frame_count, out_channels, height, width)
        }
        if self.ego_motion_head is not None:
            result["ego_motion"] = (
                self.ego_motion_head(cond).view(batch_size, 1, frame_count, 6)
                .expand(batch_size, n_hypotheses, frame_count, 6).clone()
            )
        if self.all_camera_ego_motion_head is not None:
            result["all_camera_ego_motion"] = (
                self.all_camera_ego_motion_head(cond)
                .view(batch_size, 1, frame_count, self.ego_motion_num_cameras, 6)
                .permute(0, 1, 3, 2, 4)
                .expand(batch_size, n_hypotheses, self.ego_motion_num_cameras, frame_count, 6)
                .clone()
            )
        return result
