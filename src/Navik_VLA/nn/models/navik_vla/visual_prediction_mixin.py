"""Visual DiT world-model head of NavikVLM: frame-prediction loss and future-frame sampling."""

import torch

from Navik_VLA.core.exceptions import ModelInputError
from Navik_VLA.nn.models.navik_vla.visual_prediction_unpacker import VisualPredictionUnpacker
from Navik_VLA.nn.models.visual_prediction.observed_frame import last_observed_frame


class VisualPredictionMixin:
    """Visual DiT world-model head of NavikVLM: frame-prediction loss and future-frame sampling.

    Mixed into :class:`NavikVLM`; relies on the attributes its ``__init__`` sets.
    """

    # Training loss and sampling for the world model (models/visual_prediction).
    def compute_visual_prediction_loss(
        self,
        images: torch.Tensor,
        image_mask: torch.Tensor | None = None,
        visual_context_emb: torch.Tensor | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        future_frames: torch.Tensor | None = None,
        future_geometry: torch.Tensor | None = None,
        future_valid: torch.Tensor | None = None,
        ssim_weight: float = 0.1,
        temporal_weight: float = 0.05,
        future_optical_flow: torch.Tensor | None = None,
        future_ego_motion: torch.Tensor | None = None,
        future_all_camera_ego_motion: torch.Tensor | None = None,
        future_dino_targets: torch.Tensor | None = None,
        future_depth_residual: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Train the DiT video-prediction head to predict frames beyond the observed context.

        Returns:
            (total_loss, sub_losses_dict) where sub_losses_dict contains
            loss_rgb_flow, loss_rgb_edge, loss_rgb_ssim, loss_rgb_temporal.
        """
        # 1. Nothing to train without the world model or without target frames.
        zero = torch.tensor(0.0, device=images.device)
        empty: dict = {}

        if self.meanflow_visual_predictor is None or future_frames is None:
            return zero, empty

        if visual_context_emb is None:
            raise ModelInputError(
                "visual_context_emb is required by compute_visual_prediction_loss."
            )

        # 2. Predict as many frames as we have both queries and targets for.
        B, P, _, H, W = future_frames.shape
        if world_video_query_hiddens is not None:
            n_wv = world_video_query_hiddens.size(1)
        else:
            n_wv = self.meanflow_visual_predictor.num_predict_frames
        p_predict = min(n_wv, P, self.meanflow_visual_predictor.num_predict_frames)
        future_targets = future_frames[:, :p_predict]

        # 3. Encode preceding future frames into TPV+image tokens for sliding-window training.
        vp = self.meanflow_visual_predictor
        future_context_emb = None
        if vp.targets.has_rgb and p_predict > 1:
            with torch.no_grad():
                encoded_fut = self.encode_visual_context_from_past_vit(
                    future_targets[:, : p_predict - 1, : vp.rgb_channels]
                )
            tokens_per_frame = encoded_fut.size(1) // (p_predict - 1)
            future_context_emb = encoded_fut.view(B, p_predict - 1, tokens_per_frame, -1)

        # 4. MeanFlow loss plus the image-space / geometry / flow / ego-motion losses.
        present_frame = last_observed_frame(images, image_mask)
        out = vp.compute_loss(
            future_targets, visual_context_emb,
            num_frames=p_predict,
            world_video_query_hiddens=world_video_query_hiddens,
            ssim_weight=ssim_weight,
            temporal_weight=temporal_weight,
            future_context_emb=future_context_emb,
            future_geometry=None if future_geometry is None else future_geometry[:, :p_predict],
            geometry_valid=None if future_valid is None else future_valid[:, :p_predict],
            future_optical_flow=future_optical_flow,
            future_ego_motion=future_ego_motion,
            future_all_camera_ego_motion=future_all_camera_ego_motion,
            future_dino_targets=None if future_dino_targets is None else future_dino_targets[:, :p_predict],
            future_depth_residual=None if future_depth_residual is None else future_depth_residual[:, :p_predict],
            present_frame=present_frame,
            action_hiddens=action_hiddens,
        )
        return out["loss_rgb_total"], out

    @torch.no_grad()
    def predict_visual_future(
        self,
        past_rgb: torch.Tensor,
        visual_context_emb: torch.Tensor | None = None,
        num_frames: int = 3,
        world_video_query_hiddens: torch.Tensor | None = None,
        num_ode_steps: int | None = None,
        image_mask: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample future frames/geometry autoregressively from ``past_rgb [B, T, 3, H, W]``."""
        if self.meanflow_visual_predictor is None:
            return {}

        if past_rgb.dim() == 4:
            past_rgb = past_rgb.unsqueeze(1)

        # Training conditions every frame on the same decoder context, so inference does too. Only
        # without one is the context pooled from the vision encoder.
        if visual_context_emb is None:
            visual_context_emb = self.encode_visual_context_from_past_vit(
                past_rgb, image_mask=image_mask
            )

        # Roll out autoregressively, encoding each generated frame into the sliding window.
        H, W = past_rgb.shape[-2], past_rgb.shape[-1]
        vp = self.meanflow_visual_predictor
        present_frame = last_observed_frame(past_rgb, image_mask)
        samples = vp.predict_future_frames(
            H, W, visual_context_emb,
            num_frames=num_frames,
            num_steps=num_ode_steps,
            world_video_query_hiddens=world_video_query_hiddens,
            frame_encoder=(
                (lambda img: self.encode_visual_context_from_past_vit(img.unsqueeze(1)))
                if vp.targets.has_rgb
                else None
            ),
            present_frame=present_frame,
            action_hiddens=action_hiddens,
        )
        return VisualPredictionUnpacker.unpack_autoregressive(
            vp,
            samples,
            visual_context_emb=visual_context_emb,
            num_frames=num_frames,
            world_video_query_hiddens=world_video_query_hiddens,
            batch_size=past_rgb.size(0),
        )

    @torch.no_grad()
    def predict_n_depth_futures(
        self,
        past_rgb: torch.Tensor,
        visual_context_emb: torch.Tensor | None = None,
        num_frames: int = 4,
        n_hypotheses: int | None = None,
        world_video_query_hiddens: torch.Tensor | None = None,
        num_ode_steps: int | None = None,
        image_mask: torch.Tensor | None = None,
        action_hiddens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Predict ``n_hypotheses`` stochastic future depth/flow/ego-motion rollouts ``[B, N, num_frames, ...]``.

        Defaults ``n_hypotheses`` to ``config.world_model_num_depth_hypotheses`` (``1`` by default),
        so depth-action consistency evaluates against 1 depth rollout unless configured otherwise.
        Works directly when RGB and surface normals are omitted (e.g. ``world_model_targets=("depth",)``).
        """
        if self.meanflow_visual_predictor is None:
            return {}
        if past_rgb.dim() == 4:
            past_rgb = past_rgb.unsqueeze(1)
        if visual_context_emb is None:
            visual_context_emb = self.encode_visual_context_from_past_vit(past_rgb, image_mask=image_mask)
        H, W = past_rgb.shape[-2], past_rgb.shape[-1]
        vp = self.meanflow_visual_predictor
        n_hyp = int(n_hypotheses if n_hypotheses is not None else getattr(self.config, "world_model_num_depth_hypotheses", 1))
        present_frame = last_observed_frame(past_rgb, image_mask)
        raw = vp.predict_n_future_frames(
            H,
            W,
            visual_context_emb,
            n_hypotheses=n_hyp,
            num_frames=num_frames,
            num_steps=num_ode_steps,
            world_video_query_hiddens=world_video_query_hiddens,
            present_frame=present_frame,
            action_hiddens=action_hiddens,
        )
        return VisualPredictionUnpacker.unpack_hypotheses(vp, raw)
