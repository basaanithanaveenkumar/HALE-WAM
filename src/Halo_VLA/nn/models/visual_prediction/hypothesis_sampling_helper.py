"""Multi-hypothesis and DINO-latent sampling helpers for RGBFramePredictor."""

from __future__ import annotations

import torch


class HypothesisSamplingHelper:
    """Executes DINO-latent, joint-pair, and multi-hypothesis MeanFlow sampling."""

    @staticmethod
    def sample_dino_latent_flow(
        predictor,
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
        assert predictor.dino_pca is not None
        rows, cols = predictor._dino_latent_grid_side(height, width)
        eff_frames = max(1, frame_count // predictor.dino_pca.temporal_stack)
        latent_ch = predictor.dino_pca.out_channels
        dino_noise = torch.randn(batch_size * eff_frames, latent_ch, rows, cols, device=device)
        cond_lat = cond.reshape(batch_size, frame_count, -1)[:, :eff_frames].reshape(batch_size * eff_frames, -1)
        ctx_lat = (
            context_tokens.reshape(batch_size, frame_count, context_tokens.size(1), -1)[:, :eff_frames].reshape(
                batch_size * eff_frames, context_tokens.size(1), -1
            )
            if context_tokens is not None
            else None
        )
        vel_fn = predictor.velocity_fn(
            cond_lat, cond_null, guidance_scale, context_tokens=ctx_lat, num_frames=eff_frames
        )
        latents = predictor.mean_flow.sample(vel_fn, dino_noise, step_count)  # [B*G, C_lat, R, C]
        return latents.view(batch_size, eff_frames, latent_ch, rows, cols)

    @staticmethod
    def run_spatial_sample(
        predictor,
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
        if predictor.uses_dino_latent_dit:
            rows, cols = predictor._dino_latent_grid_side(height, width)
            dino_noise = torch.randn(count, predictor.targets.dino_dim, rows, cols, device=device)
            vel_fn = predictor.velocity_fn(
                cond, cond_null, guidance_scale, context_tokens=context_tokens, num_frames=frame_count
            )
            dino_latents = predictor.mean_flow.sample(vel_fn, dino_noise, step_count)
            assert predictor.dino_pixel_decoder is not None
            return predictor.dino_pixel_decoder(
                dino_latents, height=height, width=width, present_frame=highway_frames
            )
        if predictor.uses_joint_dino_flow:
            p_count = (height // predictor.dit_rgb.patch_size) * (width // predictor.dit_rgb.patch_size)
            dino_noise = torch.randn(count, p_count, predictor.targets.dino_dim, device=device)
            pair_fn = predictor.pair_velocity_fn(
                cond, cond_null, guidance_scale,
                highway_frames=highway_frames, context_tokens=context_tokens, num_frames=frame_count,
            )
            frames, _ = predictor.mean_flow.sample_pair(pair_fn, noise, dino_noise, step_count)
            return frames
        vel_fn = predictor.velocity_fn(
            cond, cond_null, guidance_scale,
            highway_frames=highway_frames, context_tokens=context_tokens, num_frames=frame_count,
        )
        return predictor.mean_flow.sample(vel_fn, noise, step_count)

    @classmethod
    @torch.no_grad()
    def sample_n_hypotheses(
        cls,
        predictor,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        *,
        n_hypotheses: int,
        num_frames: int,
        num_steps: int | None,
        world_video_query_hiddens: torch.Tensor | None,
        frame_offset: int,
        guidance_scale: float,
        present_frame: torch.Tensor | None,
        action_hiddens: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``n_hypotheses`` stochastic world-model futures ``[B, N, F, C, H, W]``."""
        frame_count = min(num_frames, predictor.num_predict_frames)
        step_count = num_steps or predictor.config.dit_num_sample_steps
        batch_size = text_emb.size(0)
        out_channels = predictor.rgb_channels + predictor.geometry_channels

        highway_rep = None
        if present_frame is not None and (
            predictor.dit_rgb.spatial_highway_embed is not None or predictor.dino_pixel_decoder is not None
        ):
            hw = present_frame[:, None, None].expand(-1, n_hypotheses, frame_count, -1, -1, -1)
            highway_rep = hw.reshape(batch_size * n_hypotheses * frame_count, hw.size(3), hw.size(4), hw.size(5))

        cond = predictor._create_all_frame_contexts(
            text_emb, frame_count, world_video_query_hiddens, frame_offset=frame_offset
        )
        cond_rep = (
            cond.view(batch_size, frame_count, -1).unsqueeze(1)
            .expand(batch_size, n_hypotheses, frame_count, -1)
            .reshape(batch_size * n_hypotheses * frame_count, -1)
        )
        cond_null = None
        if guidance_scale > 1.0:
            cnull = predictor._create_all_frame_contexts(
                text_emb, frame_count, world_video_query_hiddens, frame_offset=frame_offset,
                cfg_drop_mask=torch.ones(batch_size, dtype=torch.bool, device=text_emb.device),
            )
            cond_null = (
                cnull.view(batch_size, frame_count, -1).unsqueeze(1)
                .expand(batch_size, n_hypotheses, frame_count, -1)
                .reshape(batch_size * n_hypotheses * frame_count, -1)
            )
        ctx_tokens = predictor._build_spatial_action_tokens(text_emb, frame_count, action_hiddens=action_hiddens)
        ctx_rep = (
            ctx_tokens.view(batch_size, frame_count, ctx_tokens.size(1), -1).unsqueeze(1)
            .expand(batch_size, n_hypotheses, frame_count, -1, -1)
            .reshape(batch_size * n_hypotheses * frame_count, ctx_tokens.size(1), -1)
        )
        x_prior_base = predictor.build_spatial_prior(text_emb, frame_count, height, width)
        x_prior_rep = (
            x_prior_base.view(batch_size, 1, frame_count, out_channels, height, width)
            .expand(batch_size, n_hypotheses, frame_count, out_channels, height, width)
            .reshape(batch_size * n_hypotheses * frame_count, out_channels, height, width)
            if x_prior_base is not None
            else None
        )
        noise = predictor.mean_flow.draw_initial_noise(
            (batch_size * n_hypotheses * frame_count, out_channels, height, width),
            text_emb.device, x_prior=x_prior_rep, prior_std=predictor.prior_std,
        )
        frames = cls.run_spatial_sample(
            predictor, batch_size * n_hypotheses * frame_count, frame_count, height, width,
            cond_rep, cond_null, ctx_rep, highway_rep, noise, guidance_scale, step_count, text_emb.device,
        )
        result: dict[str, torch.Tensor] = {
            "frames": frames.view(batch_size, n_hypotheses, frame_count, out_channels, height, width)
        }
        if predictor.ego_motion_head is not None:
            result["ego_motion"] = (
                predictor.ego_motion_head(cond).view(batch_size, 1, frame_count, 6)
                .expand(batch_size, n_hypotheses, frame_count, 6).clone()
            )
        if predictor.all_camera_ego_motion_head is not None:
            result["all_camera_ego_motion"] = (
                predictor.all_camera_ego_motion_head(cond)
                .view(batch_size, 1, frame_count, predictor.ego_motion_num_cameras, 6)
                .permute(0, 1, 3, 2, 4)
                .expand(batch_size, n_hypotheses, predictor.ego_motion_num_cameras, frame_count, 6)
                .clone()
            )
        return result
