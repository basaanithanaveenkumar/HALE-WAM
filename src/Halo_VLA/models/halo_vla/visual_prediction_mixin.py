"""Visual DiT world-model head of HaloVLM: frame-prediction loss and future-frame sampling."""

import torch

from Halo_VLA.data_gen.geometry_encoding import decode_depth
from Halo_VLA.exceptions import ModelInputError
from Halo_VLA.models.visual_prediction.observed_frame import (
    last_frame_per_camera,
    last_observed_frame,
)


class VisualPredictionMixin:
    """Visual DiT world-model head of HaloVLM: frame-prediction loss and future-frame sampling.

    Mixed into :class:`HaloVLM`; relies on the attributes its ``__init__`` sets.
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
        perceptual_weight: float = 0.1,
        ssim_weight: float = 0.1,
        temporal_weight: float = 0.05,
        future_optical_flow: torch.Tensor | None = None,
        future_ego_motion: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Train the DiT video-prediction head to predict frames beyond the observed context.

        Returns:
            (total_loss, sub_losses_dict) where sub_losses_dict contains
            loss_rgb_flow, loss_rgb_perceptual, loss_rgb_ssim, loss_rgb_temporal.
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

        # 3. The last observed frame anchors the prediction.
        cameras = getattr(self.config, "num_cameras", 1)
        if cameras > 1:  # each camera's frames are anchored on that camera's newest observed frame
            per_camera = last_frame_per_camera(images, cameras)  # [B, C, 3, H, W]
            last_ctx = per_camera.repeat_interleave(p_predict // cameras, dim=1)  # [B, C * p, 3, H, W]
        else:
            last_ctx = last_observed_frame(images, image_mask)  # [B, 3, H, W]

        # 4. MeanFlow loss plus the image-space / geometry / flow / ego-motion losses.
        out = self.meanflow_visual_predictor.compute_loss(
            future_targets, visual_context_emb,
            num_frames=p_predict,
            world_video_query_hiddens=world_video_query_hiddens,
            perceptual_weight=perceptual_weight,
            ssim_weight=ssim_weight,
            temporal_weight=temporal_weight,
            last_context_frame=last_ctx,
            future_geometry=None if future_geometry is None else future_geometry[:, :p_predict],
            geometry_valid=None if future_valid is None else future_valid[:, :p_predict],
            future_optical_flow=future_optical_flow,
            future_ego_motion=future_ego_motion,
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
    ) -> dict[str, torch.Tensor]:
        """
        Sample future RGB frames from the DiT head autoregressively.

        Args:
            past_rgb: [B, T, 3, H, W] or [B, 3, H, W]
            visual_context_emb: [B, emb_dim], the third return of ``forward``; pooled from the
                vision encoder when ``None``.
            num_frames: number of future frames to generate (default: 3).
            world_video_query_hiddens: [B, n_wv, emb_dim] optional - 4th return of
                ``forward``; supplies per-frame DiT query conditioning.
            num_ode_steps: MeanFlow steps per frame; ``config.dit_num_sample_steps`` when ``None``.

            image_mask: ``[B, T]``, 1 for real frames; needed when ``past_rgb`` holds batch padding.

        Returns:
            one entry per target: ``"rgb"`` -> [B, num_frames, 3, H, W], normalised like
            ``past_rgb``; ``"depth"`` -> [B, num_frames, 1, H, W] (metres); ``"normal"`` ->
            [B, num_frames, 3, H, W]; {} if the world model is disabled.
        """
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

        # Roll out one frame at a time, feeding each prediction back as the previous frame.
        H, W = past_rgb.shape[-2], past_rgb.shape[-1]
        vp = self.meanflow_visual_predictor
        cameras = getattr(self.config, "num_cameras", 1)
        per_camera = last_frame_per_camera(past_rgb, cameras) if cameras > 1 else None  # [B, C, 3, H, W]
        previous = last_observed_frame(past_rgb, image_mask)  # [B, 3, H, W]
        preds_rgb, preds_geometry = [], []

        for step in range(num_frames):
            if per_camera is not None:  # frames are camera-major: num_frames // C per camera
                previous = per_camera[:, step // (num_frames // cameras)]
            # 1. The query that belongs to this frame, if forward() produced one.
            wv_step = (
                world_video_query_hiddens[:, step : step + 1, :]
                if world_video_query_hiddens is not None
                and step < world_video_query_hiddens.size(1)
                else None
            )

            # 2. Sample the next frame, anchored on the previous one (observed at first, predicted later).
            # Returns [B, 1, C, H, W]; take frame 0
            sample = vp.predict_future_frames(
                H, W, visual_context_emb,
                num_frames=1,
                num_steps=num_ode_steps,
                world_video_query_hiddens=wv_step,
                frame_offset=step,
                context_frame=previous,
            )[:, 0]  # [B, C, H, W]
            if vp.targets.has_rgb:
                previous = sample[:, : vp.rgb_channels]  # the next frame is anchored on this one
                preds_rgb.append(previous)
            # without RGB every frame stays anchored on the last observed one, as in training
            preds_geometry.append(sample[:, vp.rgb_channels :])  # [B, 0, 1, 3 or 4, H, W]

        result = {}
        if preds_rgb:
            result["rgb"] = torch.stack(preds_rgb, dim=1)  # [B, num_frames, 3, H, W]
        if vp.geometry_channels:
            frames = torch.stack(preds_geometry, dim=1)  # [B, num_frames, G, H, W]
            offset = vp.rgb_channels
            if "depth" in vp.targets.names:
                depth = vp.targets.slice("depth")
                result["depth"] = decode_depth(frames[:, :, depth.start - offset : depth.stop - offset])  # metres
            if "normal" in vp.targets.names:
                normal = vp.targets.slice("normal")
                result["normal"] = torch.nn.functional.normalize(
                    frames[:, :, normal.start - offset : normal.stop - offset], dim=2
                )
            if "optical_flow" in vp.targets.names:
                flow_slice = vp.targets.slice("optical_flow")
                result["optical_flow"] = frames[:, :, flow_slice.start - offset : flow_slice.stop - offset]
        if vp.ego_motion_head is not None:
            cond = vp._create_all_frame_contexts(
                visual_context_emb, num_frames, world_video_query_hiddens, context_frames=last_observed_frame(past_rgb, image_mask)
            )
            result["ego_motion"] = vp.ego_motion_head(cond).view(past_rgb.size(0), num_frames, 6)
        return result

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
        ctx_frame = last_observed_frame(past_rgb, image_mask)
        raw = vp.predict_n_future_frames(
            H,
            W,
            visual_context_emb,
            n_hypotheses=n_hyp,
            num_frames=num_frames,
            num_steps=num_ode_steps,
            world_video_query_hiddens=world_video_query_hiddens,
            context_frame=ctx_frame,
        )
        frames = raw["frames"]  # [B, N, F, C, H, W]
        out: dict[str, torch.Tensor] = {}
        if vp.targets.has_rgb:
            out["rgb"] = frames[:, :, :, vp.targets.slice("rgb")]
        if vp.targets.has_depth:
            out["depth"] = decode_depth(frames[:, :, :, vp.targets.slice("depth")])
        if vp.targets.has_normal:
            out["normal"] = torch.nn.functional.normalize(frames[:, :, :, vp.targets.slice("normal")], dim=3)
        if vp.targets.has_optical_flow:
            out["optical_flow"] = frames[:, :, :, vp.targets.slice("optical_flow")]
        if "ego_motion" in raw:
            out["ego_motion"] = raw["ego_motion"]
        return out
