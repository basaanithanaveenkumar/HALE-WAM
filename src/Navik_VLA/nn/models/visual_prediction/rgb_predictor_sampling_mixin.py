"""Autoregressive and multi-hypothesis sampling mixin for RGBFramePredictor."""

from __future__ import annotations

from collections.abc import Callable

import torch

from Navik_VLA.nn.models.visual_prediction.hypothesis_sampling_helper import HypothesisSamplingHelper


class RGBPredictorSamplingMixin:
    """MeanFlow future-frame sampling (single-pass, autoregressive, and N-hypothesis).

    Mixed into :class:`RGBFramePredictor`; relies on the attributes its ``__init__`` sets.
    """

    def _sample_dino_latent_flow(
        self, batch_size: int, frame_count: int, height: int, width: int,
        cond: torch.Tensor, cond_null: torch.Tensor | None, context_tokens: torch.Tensor | None,
        guidance_scale: float, step_count: int, device: torch.device,
    ) -> torch.Tensor:
        """Sample PCA-compressed DINOv2 latent trajectories via MeanFlow."""
        return HypothesisSamplingHelper.sample_dino_latent_flow(
            self, batch_size, frame_count, height, width, cond, cond_null,
            context_tokens, guidance_scale, step_count, device,
        )

    def _run_spatial_sample(
        self, count: int, frame_count: int, height: int, width: int,
        cond: torch.Tensor, cond_null: torch.Tensor | None, context_tokens: torch.Tensor | None,
        highway_frames: torch.Tensor | None, noise: torch.Tensor | None,
        guidance_scale: float, step_count: int, device: torch.device,
    ) -> torch.Tensor:
        """Run MeanFlow sampling in DINO-latent-decoder, joint DINO-flow, or pixel/geometry mode."""
        return HypothesisSamplingHelper.run_spatial_sample(
            self, count, frame_count, height, width, cond, cond_null, context_tokens,
            highway_frames, noise, guidance_scale, step_count, device,
        )

    def _build_cond_pair(
        self,
        text_emb: torch.Tensor,
        n_frames: int,
        wv_queries: torch.Tensor | None,
        frame_offset: int,
        guidance_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Build conditional and optional CFG-null frame context tensors."""
        cond = self._create_all_frame_contexts(text_emb, n_frames, wv_queries, frame_offset=frame_offset)
        if guidance_scale <= 1.0:
            return cond, None
        drop_all = torch.ones(text_emb.size(0), dtype=torch.bool, device=text_emb.device)
        cond_null = self._create_all_frame_contexts(
            text_emb, n_frames, wv_queries, frame_offset=frame_offset, cfg_drop_mask=drop_all
        )
        return cond, cond_null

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
        wants_hw = present_frame is not None and (
            self.dit_rgb.spatial_highway_embed is not None
            or self.dino_pixel_decoder is not None
            or self.motion_loss is not None
        )
        highway_flat = (
            present_frame[:, None].expand(-1, frame_count, -1, -1, -1).reshape(
                batch_size * frame_count, present_frame.size(1), present_frame.size(2), present_frame.size(3)
            )
            if wants_hw
            else None
        )

        if frame_encoder is None or frame_count == 1:
            cond, cond_null = self._build_cond_pair(
                text_emb, frame_count, world_video_query_hiddens, frame_offset, guidance_scale
            )
            ctx = self._build_spatial_action_tokens(text_emb, frame_count, action_hiddens=action_hiddens)
            if self.uses_dino_latent_flow:
                return self._sample_dino_latent_flow(
                    batch_size, frame_count, height, width, cond, cond_null,
                    ctx, guidance_scale, step_count, text_emb.device,
                )
            x_prior = self.build_spatial_prior(text_emb, frame_count, height, width)
            noise = self.mean_flow.draw_initial_noise(
                (batch_size * frame_count, out_channels, height, width),
                text_emb.device, x_prior=x_prior, prior_std=self.prior_std,
            )
            frames = self._run_spatial_sample(
                batch_size * frame_count, frame_count, height, width, cond, cond_null,
                ctx, highway_flat, noise, guidance_scale, step_count, text_emb.device,
            )
            return frames.view(batch_size, frame_count, out_channels, height, width)

        window_emb = text_emb
        tokens_per_frame: int | None = None
        generated: list[torch.Tensor] = []
        hw_step = (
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
            cond, cond_null = self._build_cond_pair(
                window_emb, 1, wv_step, frame_offset + step_idx, guidance_scale
            )
            ctx = self._build_spatial_action_tokens(window_emb, 1, action_hiddens=action_hiddens)
            if self.uses_dino_latent_flow:
                return self._sample_dino_latent_flow(
                    batch_size, frame_count, height, width, cond, cond_null,
                    ctx, guidance_scale, step_count, text_emb.device,
                )
            x_prior = self.build_spatial_prior(window_emb, 1, height, width)
            noise = self.mean_flow.draw_initial_noise(
                (batch_size, out_channels, height, width),
                text_emb.device, x_prior=x_prior, prior_std=self.prior_std,
            )
            pred = self._run_spatial_sample(
                batch_size, 1, height, width, cond, cond_null,
                ctx, hw_step, noise, guidance_scale, step_count, text_emb.device,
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
        return HypothesisSamplingHelper.sample_n_hypotheses(
            self, height, width, text_emb, n_hypotheses=n_hypotheses, num_frames=num_frames,
            num_steps=num_steps, world_video_query_hiddens=world_video_query_hiddens,
            frame_offset=frame_offset, guidance_scale=guidance_scale,
            present_frame=present_frame, action_hiddens=action_hiddens,
        )
