"""Future-frame prediction with a Diffusion Transformer trained with MeanFlow.

Each predicted frame gets its own conditioning vector: a query (the decoder's hidden state at
``<halo_world_video>``, or a learned per-frame token) cross-attends to the context embedding, then
a frame-index embedding and an encoding of the previous frame are added. The DiT learns the
average velocity ``u(z_r, r, t)`` from noise to the target frame (see
:mod:`~Halo_VLA.models.visual_prediction.mean_flow`), so a frame is sampled in a few steps.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from Halo_VLA.exceptions import ModelInputError
from Halo_VLA.models.visual_prediction.geometry_loss import GeometryLoss
from Halo_VLA.models.visual_prediction.losses import (
    F_func_temporal,
    _get_vgg_loss,
    _ssim_loss,
    make_dit_config,
)
from Halo_VLA.models.visual_prediction.mean_flow import MeanFlow, VelocityFn
from Halo_VLA.models.visual_prediction.optical_flow_loss import OpticalFlowLoss
from Halo_VLA.models.visual_prediction.world_model_targets import WorldModelTargets
from Halo_VLA.nn.backbones import DiT
from Halo_VLA.nn.heads import EgoMotionHead


# Frame index positional embedding
def _frame_pos_embedding(frame_indices: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding ``[N, dim]`` of frame indices, so frame 0 and frame 4 look different."""
    half = dim // 2
    freqs = torch.exp(
        -torch.arange(half, dtype=torch.float32, device=frame_indices.device)
        * (math.log(10000.0) / max(half - 1, 1))
    )
    args = frame_indices.float().unsqueeze(1) * freqs.unsqueeze(0)  # [N, half]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)    # [N, dim]


class RGBFramePredictor(nn.Module):
    """DiT that predicts up to ``num_predict_frames`` future RGB frames.

    Call :meth:`compute_loss` in training and :meth:`predict_future_frames` at inference.
    """

    def __init__(self, config: Any, num_predict_frames: int = 4):
        """
        Args:
            config: ``HaloVLMConfig`` (its ``dit_*`` fields and ``emb_dim``).
            num_predict_frames: most frames that can be predicted; one learned token each.
        """
        super().__init__()
        self.config = config
        self.num_predict_frames = num_predict_frames

        # 1. The diffusion transformer that works on pixels, and how it is trained and sampled.
        self.mean_flow = MeanFlow.from_config(config)
        # RGB channels (typically 3 for RGB)
        rgb_ch = getattr(config, "rgb_channels", getattr(config, "dit_rgb_in_channels", 3))
        context_dim = config.emb_dim

        # One DiT denoises every predicted channel together, stacked RGB, depth, normals, optical_flow
        # (whichever are enabled). RGB and normals can be omitted freely (e.g. [depth] or [depth, optical_flow]).
        self.targets = WorldModelTargets(getattr(config, "world_model_targets", ("rgb",)))
        self.rgb_channels = self.targets.rgb_channels
        self.geometry_channels = self.targets.channels - self.rgb_channels
        self.dit_rgb = DiT(make_dit_config(config, self.targets.channels, self.targets.channels))
        self.geometry_loss: GeometryLoss | None = None
        self.geometry_loss_weight = getattr(config, "geometry_loss_weight", 1.0)
        if self.targets.surface_geometry_channels:
            self.geometry_loss = GeometryLoss(
                depth_weight=getattr(config, "depth_loss_weight", 1.0),
                normal_weight=getattr(config, "normal_loss_weight", 1.0),
                consistency_weight=getattr(config, "consistency_loss_weight", 0.1),
                depth_multiscale_weight=getattr(config, "depth_multiscale_weight", 0.5),
                normal_multiscale_weight=getattr(config, "normal_multiscale_weight", 0.5),
                multiscale_levels=getattr(config, "multiscale_levels", 4),
                has_depth=self.targets.has_depth,
                has_normal=self.targets.has_normal,
            )
        self.optical_flow_loss: OpticalFlowLoss | None = None
        self.optical_flow_loss_weight = getattr(config, "optical_flow_loss_weight", 1.0)
        if self.targets.has_optical_flow:
            self.optical_flow_loss = OpticalFlowLoss(
                flow_weight=1.0,
                smoothness_weight=getattr(config, "optical_flow_smoothness_weight", 0.1),
            )
        self.ego_motion_enabled = bool(getattr(config, "ego_motion_enabled", False))
        self.ego_motion_loss_weight = getattr(config, "ego_motion_loss_weight", 0.5)
        self.ego_motion_head: EgoMotionHead | None = (
            EgoMotionHead(context_dim, hidden_dim=max(128, context_dim // 2))
            if self.ego_motion_enabled
            else None
        )
        # Flow error weights: RGB lowest next to geometry, normalised to keep the loss's scale.
        weights = self.targets.flow_weights(getattr(config, "rgb_flow_weight", 0.25))
        if weights is not None:
            self.register_buffer("channel_weights", weights, persistent=False)
        else:
            self.channel_weights = None

        # 2. One learned query per predicted frame.
        self.world_action_tokens = nn.Parameter(
            torch.empty(num_predict_frames, context_dim)
        )
        # A larger std keeps the per-frame tokens distinct from the start.
        # Higher std so tokens start distinguishable - critical for per-frame diversity.
        nn.init.normal_(self.world_action_tokens, std=0.02 * (num_predict_frames ** 0.5))

        # 3. The query cross-attends to the context, followed by a small feed-forward block.
        num_heads = getattr(config, "dit_num_heads", 12)
        attn_drop = getattr(config, "dit_attn_drop", 0.0)
        self.text_action_cross_attn = nn.MultiheadAttention(
            embed_dim=context_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=attn_drop,
        )

        # Pre-FFN norm (after cross-attn residual)
        self.cross_attn_norm = nn.LayerNorm(context_dim)

        # Feed-forward block - 2x expansion keeps conditioning lightweight
        self.cross_attn_proj = nn.Sequential(
            nn.Linear(context_dim, context_dim * 2),
            nn.GELU(),
            nn.Linear(context_dim * 2, context_dim),
        )

        # Post-FFN norm (residual + norm, mirrors standard transformer block)
        self.proj_norm = nn.LayerNorm(context_dim)

        # 4. Decoder hidden states, when given, replace the learned queries.
        wv_in = getattr(config, "emb_dim", context_dim)
        self.wv_query_proj = (
            nn.Linear(wv_in, context_dim) if wv_in != context_dim else nn.Identity()
        )

        # 5. An explicit "which frame is this" signal.
        self.frame_pos_proj = nn.Linear(context_dim, context_dim)

        # 6. Encoder for the previous camera frame (always RGB, also when RGB is not predicted),
        #    giving the DiT direct pixel information about the scene.
        self.context_frame_enc = nn.Sequential(
            nn.Conv2d(rgb_ch, context_dim // 4, kernel_size=8, stride=8, padding=0),
            nn.GELU(),
            nn.Conv2d(context_dim // 4, context_dim // 2, kernel_size=4, stride=4, padding=0),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(context_dim // 2, context_dim),
            nn.LayerNorm(context_dim),
        )
        # 7. Learned "no condition" vector for classifier-free guidance, and dropout on the frame
        # encoding so the model does not rely on perfect previous frames.
        # Null token used during CFG training dropout (learned, not fixed zeros).
        self.cfg_null_context = nn.Parameter(torch.zeros(context_dim))
        ctx_drop = getattr(config, "context_frame_dropout", 0.2)
        self.context_frame_dropout = nn.Dropout(p=ctx_drop)

    def _create_augmented_context(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        frame_idx: Optional[int] = None,
        world_video_query: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Conditioning vector ``[B, emb_dim]`` for a single frame.

        Args:
            text_emb: ``[B, S, emb_dim]``, or ``[B, emb_dim]`` treated as one token.
            num_frames: frames being predicted.
            frame_idx: which learned token to use; their mean when ``None``.
            world_video_query: ``[B, emb_dim]`` decoder state that replaces the learned token.
        """
        batch_size = text_emb.size(0)

        # 1. Make the context a sequence.
        # Handle text embedding shape: convert to [B, seq_len, emb_dim]
        if text_emb.dim() == 2:
            # [B, emb_dim] -> [B, 1, emb_dim] (treat as single token)
            text_emb_seq = text_emb.unsqueeze(1)
        else:
            # Already [B, seq_len, emb_dim]
            text_emb_seq = text_emb

        # 2. Pick the query: the decoder's state if we have it, else the learned token.
        if world_video_query is not None:
            action_query = self.wv_query_proj(world_video_query).unsqueeze(1)  # [B, 1, context_dim]
        else:
            # Fall back to learnable world_action_tokens (static per-frame embeddings).
            action_tokens = self.world_action_tokens[:num_frames]  # [num_frames, emb_dim]
            if frame_idx is not None:
                action_token = action_tokens[frame_idx]  # [emb_dim]
            else:
                action_token = action_tokens.mean(dim=0)  # [emb_dim]
            action_query = action_token.unsqueeze(0).unsqueeze(0).expand(batch_size, -1, -1)
            # [B, 1, context_dim]

        # 3. The query reads the context.
        attn_output, _ = self.text_action_cross_attn(
            query=action_query,
            key=text_emb_seq,
            value=text_emb_seq,
            need_weights=False,
        )
        # attn_output: [B, 1, emb_dim]

        # 4. Residual and norm, then a feed-forward block with its own residual and norm.
        # Residual + norm after cross-attention (pre-FFN norm)
        action_query_refined = self.cross_attn_norm(attn_output.squeeze(1) + action_query.squeeze(1))
        # [B, emb_dim]

        # FFN with residual + post-FFN norm (standard transformer block structure)
        conditional_emb = self.proj_norm(action_query_refined + self.cross_attn_proj(action_query_refined))
        # [B, emb_dim]

        return conditional_emb

    def _create_all_frame_contexts(
        self,
        text_emb: torch.Tensor,
        num_frames: int,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        frame_offset: int = 0,
        context_frames: Optional[torch.Tensor] = None,
        cfg_drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Conditioning vectors for all frames in one batched cross-attention call.

        Args:
            text_emb: ``[B, S, emb_dim]`` or ``[B, emb_dim]``.
            num_frames: frames to condition.
            world_video_query_hiddens: ``[B, n, emb_dim]`` or ``None``.
            frame_offset: index of the first frame, used while rolling out.
            context_frames: previous frame(s), ``[B, 3, H, W]`` or ``[B, F, 3, H, W]``.
            cfg_drop_mask: ``[B]`` bool; True samples get the null condition.

        Returns:
            ``[B * num_frames, emb_dim]``.
        """
        B = text_emb.size(0)
        text_seq = text_emb.unsqueeze(1) if text_emb.dim() == 2 else text_emb  # [B, S, D]
        S = text_seq.size(1)

        # 1. One query per frame: decoder states first, learned tokens for any frames left over.
        # Build action queries [B, num_frames, emb_dim]
        if world_video_query_hiddens is not None:
            n_wv = min(num_frames, world_video_query_hiddens.size(1))
            hiddens = world_video_query_hiddens[:, :n_wv]  # [B, n_wv, D]
            # A sample without <halo_world_video> tokens arrives as zero padding: give it the learned
            # tokens, as it would get on its own.
            present = (hiddens != 0).any(dim=-1, keepdim=True)  # [B, n_wv, 1]
            learned = self.world_action_tokens[frame_offset : frame_offset + n_wv].unsqueeze(0)  # [1, n_wv, D]
            action_query = torch.where(present, self.wv_query_proj(hiddens), learned.to(hiddens.dtype))
            if n_wv < num_frames:
                # Pad with the correct world_action_tokens (accounting for frame_offset)
                pad_start = frame_offset + n_wv
                pad_end = frame_offset + num_frames
                pad_end = min(pad_end, self.num_predict_frames)
                pad = self.world_action_tokens[pad_start:pad_end].unsqueeze(0).expand(B, -1, -1)
                action_query = torch.cat([action_query, pad], dim=1)
        else:
            # Use the world_action_tokens for the correct frame range
            token_start = frame_offset
            token_end = min(frame_offset + num_frames, self.num_predict_frames)
            action_query = self.world_action_tokens[token_start:token_end].unsqueeze(0).expand(B, -1, -1)
        # [B, num_frames, emb_dim]

        # 2. Fold frames into the batch and run cross-attention plus feed-forward once.
        # Flatten to [B*F, 1, D] and [B*F, S, D] for a single batched cross-attn call
        BF = B * num_frames
        aq_flat = action_query.reshape(BF, 1, -1)
        text_flat = text_seq.unsqueeze(1).expand(-1, num_frames, -1, -1).reshape(BF, S, -1)

        attn_out, _ = self.text_action_cross_attn(
            aq_flat, text_flat, text_flat, need_weights=False,
        )  # [BF, 1, D]

        refined = self.cross_attn_norm(attn_out.squeeze(1) + aq_flat.squeeze(1))  # [BF, D]
        cond = self.proj_norm(refined + self.cross_attn_proj(refined))             # [BF, D]

        # 3. Add the frame index.
        frame_ids = torch.arange(num_frames, device=cond.device)                  # [F]
        frame_ids = (frame_ids + frame_offset)                                     # global idx
        pos_emb = _frame_pos_embedding(frame_ids, cond.size(-1))                  # [F, D]
        pos_emb = pos_emb.unsqueeze(0).expand(B, -1, -1).reshape(BF, -1)         # [BF, D]
        cond = cond + self.frame_pos_proj(pos_emb)

        # 4. Add the encoding of the previous frame.
        if context_frames is not None:
            if context_frames.dim() == 4:
                # [B, 3, H, W] - same context for all frames in the chunk
                cf_flat = context_frames.unsqueeze(1).expand(-1, num_frames, -1, -1, -1)
                cf_flat = cf_flat.reshape(BF, *context_frames.shape[1:])
            else:
                # [B, F, 3, H, W] - per-frame context (autoregressive)
                cf_flat = context_frames[:, :num_frames].reshape(BF, *context_frames.shape[2:])
            ctx_feat = self.context_frame_enc(cf_flat)    # [BF, D]
            cond = cond + self.context_frame_dropout(ctx_feat)

        # 5. Classifier-free guidance: swap in the null vector for the dropped samples.
        if cfg_drop_mask is not None:
            # cfg_drop_mask: [B] bool - expand to [BF]
            drop_flat = cfg_drop_mask.unsqueeze(1).expand(-1, num_frames).reshape(BF)
            null = self.cfg_null_context.to(cond.dtype).unsqueeze(0).expand(BF, -1)
            cond = torch.where(drop_flat.unsqueeze(1), null, cond)

        return cond

    def velocity_fn(
        self, cond: torch.Tensor, cond_null: torch.Tensor | None = None, guidance_scale: float = 1.0
    ) -> VelocityFn:
        """The DiT as ``u(z, r, t)`` for fixed conditioning ``cond [N, emb_dim]``.

        With ``cond_null`` and ``guidance_scale > 1`` the output is pushed away from the
        unconditional prediction (classifier-free guidance).
        """

        def velocity(z: torch.Tensor, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            conditional = self.dit_rgb(z, r, cond.to(z.dtype), interval=t - r)  # [N, C, H, W]
            if cond_null is None or guidance_scale <= 1.0:
                return conditional
            unconditional = self.dit_rgb(z, r, cond_null.to(z.dtype), interval=t - r)  # [N, C, H, W]
            return unconditional + guidance_scale * (conditional - unconditional)

        return velocity

    def _to_pixels(self, frames: torch.Tensor) -> torch.Tensor:
        """Undo the dataset normalisation: ``[N, 3, H, W]`` -> pixels in ``[0, 1]``."""
        mean = frames.new_tensor(self.config.img_mean).view(1, -1, 1, 1)
        std = frames.new_tensor(self.config.img_std).view(1, -1, 1, 1)
        return (frames * std + mean).clamp(0, 1)

    def compute_loss(
        self,
        future_rgb: torch.Tensor,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        perceptual_weight: float = 0.1,
        ssim_weight: float = 0.1,
        temporal_weight: float = 0.05,
        last_context_frame: Optional[torch.Tensor] = None,
        cfg_dropout_prob: float = 0.1,
        future_geometry: Optional[torch.Tensor] = None,
        geometry_valid: Optional[torch.Tensor] = None,
        future_optical_flow: Optional[torch.Tensor] = None,
        future_ego_motion: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Training losses for multi-frame prediction.

        Besides the MeanFlow error, image losses are applied to the clean frame implied by the
        instantaneous velocity, which counters blur.

        Args:
            future_rgb: ``[B, F, 3, H, W]`` target frames.
            text_emb: ``[B, S, emb_dim]`` or ``[B, emb_dim]`` context.
            num_frames: frames to predict (clamped to what is available).
            world_video_query_hiddens: ``[B, n, emb_dim]`` or ``None``.
            perceptual_weight, ssim_weight, temporal_weight: 0 turns a loss off.
            last_context_frame: newest observed frame, ``[B, 3, H, W]``.
            cfg_dropout_prob: chance of training a sample without its condition.
            future_geometry: ``[B, F, 4, H, W]`` teacher log-depth and normals; required when the
                predictor has geometry channels.
            geometry_valid: ``[B, F, 1, H, W]`` pixels the teacher trusts.

        Returns:
            ``loss_rgb_flow`` (and its unweighted ``loss_rgb_flow_mse``), ``loss_rgb_perceptual``, ``loss_rgb_ssim``,
            ``loss_rgb_temporal`` and their weighted sum ``loss_rgb_total``.
        """
        out: dict[str, torch.Tensor] = {}

        # 1. Normalise the target shape and clamp the frame count.
        if future_rgb.dim() == 4:
            future_rgb = future_rgb.unsqueeze(1)

        num_frames = min(num_frames, future_rgb.size(1), self.num_predict_frames)
        future_rgb = future_rgb[:, :num_frames]

        # The flow runs on the targets: RGB if listed, then surface geometry and/or optical flow.
        parts = [future_rgb] if self.targets.has_rgb else []
        if self.targets.surface_geometry_channels:
            if future_geometry is None or geometry_valid is None:
                raise ModelInputError(
                    f"this world model predicts {list(self.targets.spatial_surface_targets)}; "
                    "the batch has no future_geometry"
                )
            surface_channels = [
                ch
                for name in self.targets.spatial_surface_targets
                for ch in ([0] if name == "depth" else [1, 2, 3])
            ]
            parts.append(future_geometry[:, :num_frames, surface_channels])
        if self.targets.has_optical_flow:
            if future_optical_flow is not None:
                parts.append(future_optical_flow[:, :num_frames])
            elif future_geometry is not None and future_geometry.size(2) >= 6:
                parts.append(future_geometry[:, :num_frames, 4:6])
            else:
                parts.append(torch.zeros_like(future_rgb[:, :, :2]))
        if self.geometry_channels and geometry_valid is None:
            geometry_valid = torch.ones_like(future_rgb[:, :, :1])
        elif geometry_valid is not None:
            geometry_valid = geometry_valid[:, :num_frames]
        targets = torch.cat(parts, dim=2)  # [B, nF, C, H, W]

        B, nF, C, H, W = targets.shape
        device = targets.device

        # 2. The camera frame each target is conditioned on: with RGB predicted, the last observed
        #    one and then the preceding target (as at inference, where predictions are chained);
        #    without RGB, the last observed frame for every target (no RGB is generated to chain).
        prev_frames = None
        if last_context_frame is not None:
            if last_context_frame.dim() == 5:  # one anchor per target frame (several cameras)
                prev_frames = last_context_frame[:, :nF]
            elif self.targets.has_rgb:
                prev_frames = torch.cat([last_context_frame.unsqueeze(1), future_rgb[:, :-1]], dim=1)
            else:
                prev_frames = last_context_frame.unsqueeze(1).expand(-1, nF, -1, -1, -1)  # [B, nF, 3, H, W]

        # 3. Choose which samples train without a condition.
        # CFG dropout mask: randomly drop conditioning for some batch items
        cfg_drop = (
            torch.rand(B, device=device) < cfg_dropout_prob
            if self.training and cfg_dropout_prob > 0
            else None
        )

        # 4. Build the conditioning and fold frames into the batch.
        cond_all = self._create_all_frame_contexts(
            text_emb, nF, world_video_query_hiddens,
            context_frames=prev_frames,
            cfg_drop_mask=cfg_drop,
        )
        targets_flat = targets.reshape(B * nF, C, H, W)

        # 5. MeanFlow loss on the average velocity.
        flow = self.mean_flow.loss(self.velocity_fn(cond_all), targets_flat, self.channel_weights)
        v_pred = flow["prediction"]  # [B*F, C, H, W]
        out["loss_rgb_flow"] = flow["loss"]
        out["loss_rgb_flow_mse"] = flow["mse"]

        # 6. The clean frame implied by the prediction, x1 = z_r + (1 - r) * u. That holds for the
        #    instantaneous velocity only, so the image losses use the samples with r = t.
        instant = flow["t"] == flow["r"]  # [B*F]
        perc_loss = torch.tensor(0.0, device=device)
        ssim_loss = torch.tensor(0.0, device=device)
        estimate = None
        if bool(instant.any()):
            start = flow["r"][instant].view(-1, 1, 1, 1)  # [n, 1, 1, 1]
            estimate = flow["z_r"][instant] + (1.0 - start) * v_pred[instant]  # [n, C, H, W]
        if estimate is not None and self.targets.has_rgb:
            # Frames are normalised; the image losses need real pixels in [0, 1].
            x1_hat = self._to_pixels(estimate[:, : self.rgb_channels])
            x1_tgt = self._to_pixels(targets_flat[instant][:, : self.rgb_channels])
            # 7. Feature-space (VGG) loss.
            if perceptual_weight > 0:
                vgg = _get_vgg_loss(device)
                if vgg is not None:
                    perc_loss = vgg(x1_hat.float(), x1_tgt.float())
            # 8. Structural similarity loss.
            if ssim_weight > 0:
                ssim_loss = _ssim_loss(x1_hat, x1_tgt)
        out["loss_rgb_perceptual"] = perc_loss
        out["loss_rgb_ssim"] = ssim_loss

        # 8b. Depth and normal terms on the same clean estimate.
        geometry_total = torch.tensor(0.0, device=device)
        if self.geometry_loss is not None and estimate is not None:
            valid_flat = geometry_valid.reshape(B * nF, 1, H, W)[instant]  # [n, 1, H, W]
            geom_parts = []
            if self.targets.has_depth:
                geom_parts.append(estimate[:, self.targets.slice("depth")])
            if self.targets.has_normal:
                geom_parts.append(estimate[:, self.targets.slice("normal")])
            tgt_parts = []
            if self.targets.has_depth:
                tgt_parts.append(targets_flat[instant][:, self.targets.slice("depth")])
            if self.targets.has_normal:
                tgt_parts.append(targets_flat[instant][:, self.targets.slice("normal")])
            parts = self.geometry_loss(torch.cat(geom_parts, dim=1), torch.cat(tgt_parts, dim=1), valid_flat)
            out.update(parts)
            geometry_total = parts["loss_geometry"]
        if estimate is not None and "depth" in self.targets.names:
            # the clean estimates, for losses that compare predicted depth with predicted actions
            out["depth_estimate"] = estimate[:, self.targets.slice("depth")]  # [n, 1, H, W] encoded
            out["estimate_rows"] = instant.nonzero()[:, 0]  # index into B * frames
            out["estimate_frames"] = nF

        # 8c. Optical flow endpoint + smoothness losses on the clean flow estimate.
        flow_total = torch.tensor(0.0, device=device)
        if self.optical_flow_loss is not None and estimate is not None:
            valid_flat = geometry_valid.reshape(B * nF, 1, H, W)[instant]
            flow_slice = self.targets.slice("optical_flow")
            flow_parts = self.optical_flow_loss(estimate[:, flow_slice], targets_flat[instant][:, flow_slice], valid_flat)
            out.update(flow_parts)
            flow_total = flow_parts["loss_optical_flow"]

        # 8d. Optional 6-DoF relative camera ego-motion head.
        ego_total = torch.tensor(0.0, device=device)
        if self.ego_motion_head is not None:
            pred_ego = self.ego_motion_head(cond_all).view(B, nF, 6)
            out["ego_motion_pred"] = pred_ego
            if future_ego_motion is not None:
                ego_tgt = future_ego_motion[:, :nF].float()
                ego_total = F.smooth_l1_loss(pred_ego, ego_tgt, beta=0.05)
                out["loss_ego_motion"] = ego_total

        # 9. Neighbouring frames should have similar velocities.
        temp_loss = torch.tensor(0.0, device=device)
        if temporal_weight > 0 and nF >= 2:
            v_frames = v_pred.view(B, nF, C, H, W)          # [B, nF, C, H, W]
            temp_loss = F_func_temporal(v_frames)
        out["loss_rgb_temporal"] = temp_loss

        # 10. Weighted total.
        total = (
            flow["loss"]
            + perceptual_weight * perc_loss
            + ssim_weight       * ssim_loss
            + temporal_weight   * temp_loss
            + self.geometry_loss_weight * geometry_total
            + self.optical_flow_loss_weight * flow_total
            + self.ego_motion_loss_weight * ego_total
        )
        out["loss_rgb_total"] = total
        return out

    @torch.no_grad()
    def predict_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        frame_offset: int = 0,
        context_frame: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Generate future RGB frames with MeanFlow, with optional classifier-free guidance.

        Args:
            height, width: output size.
            text_emb: ``[B, S, emb_dim]`` or ``[B, emb_dim]``.
            num_frames: frames to generate.
            num_steps: network evaluations per frame; ``config.dit_num_sample_steps`` when ``None``.
            world_video_query_hiddens: ``[B, n, emb_dim]`` or ``None``.
            frame_offset: index of the first generated frame.
            context_frame: newest observed frame, ``[B, 3, H, W]``.
            guidance_scale: 1.0 means no guidance.

        Returns:
            ``[B, num_frames, C, height, width]`` stacked as :class:`WorldModelTargets` says: RGB
            (normalised like the inputs) if predicted, encoded log-depth, normal xyz.
        """
        num_frames = min(num_frames, self.num_predict_frames)
        num_steps = num_steps or self.config.dit_num_sample_steps
        B = text_emb.size(0)
        rgb_channels = self.rgb_channels + self.geometry_channels

        # 1. Conditioning with the context.
        cond = self._create_all_frame_contexts(
            text_emb, num_frames, world_video_query_hiddens,
            frame_offset=frame_offset,
            context_frames=context_frame,
        )  # [B*F, emb_dim]
        # 2. Conditioning without it, only needed for guidance.
        cond_null = None
        if guidance_scale > 1.0:
            cond_null = self._create_all_frame_contexts(
                text_emb, num_frames, world_video_query_hiddens,
                frame_offset=frame_offset,
                cfg_drop_mask=torch.ones(B, dtype=torch.bool, device=text_emb.device),
            )
        # 3. From noise to frames.
        noise = torch.randn(B * num_frames, rgb_channels, height, width, device=text_emb.device)
        frames = self.mean_flow.sample(self.velocity_fn(cond, cond_null, guidance_scale), noise, num_steps)
        return frames.view(B, num_frames, rgb_channels, height, width)

    @torch.no_grad()
    def predict_n_future_frames(
        self,
        height: int,
        width: int,
        text_emb: torch.Tensor,
        n_hypotheses: int = 1,
        num_frames: int = 4,
        num_steps: int | None = None,
        world_video_query_hiddens: Optional[torch.Tensor] = None,
        frame_offset: int = 0,
        context_frame: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Sample ``n_hypotheses`` stochastic world-model futures ``[B, N, num_frames, C, H, W]``
        and optional 6-DoF ``ego_motion`` ``[B, N, num_frames, 6]``."""
        num_frames = min(num_frames, self.num_predict_frames)
        num_steps = num_steps or self.config.dit_num_sample_steps
        B = text_emb.size(0)
        channels = self.rgb_channels + self.geometry_channels

        cond = self._create_all_frame_contexts(
            text_emb,
            num_frames,
            world_video_query_hiddens,
            frame_offset=frame_offset,
            context_frames=context_frame,
        )  # [B*F, D]
        cond_rep = (
            cond.view(B, num_frames, -1)
            .unsqueeze(1)
            .expand(B, n_hypotheses, num_frames, -1)
            .reshape(B * n_hypotheses * num_frames, -1)
        )
        cond_null = None
        if guidance_scale > 1.0:
            cnull = self._create_all_frame_contexts(
                text_emb,
                num_frames,
                world_video_query_hiddens,
                frame_offset=frame_offset,
                cfg_drop_mask=torch.ones(B, dtype=torch.bool, device=text_emb.device),
            )
            cond_null = (
                cnull.view(B, num_frames, -1)
                .unsqueeze(1)
                .expand(B, n_hypotheses, num_frames, -1)
                .reshape(B * n_hypotheses * num_frames, -1)
            )
        noise = torch.randn(B * n_hypotheses * num_frames, channels, height, width, device=text_emb.device)
        frames = self.mean_flow.sample(self.velocity_fn(cond_rep, cond_null, guidance_scale), noise, num_steps)
        out: dict[str, torch.Tensor] = {
            "frames": frames.view(B, n_hypotheses, num_frames, channels, height, width)
        }
        if self.ego_motion_head is not None:
            ego = self.ego_motion_head(cond).view(B, 1, num_frames, 6).expand(B, n_hypotheses, num_frames, 6).clone()
            out["ego_motion"] = ego
        return out


# Public name used by HaloVLM and the scripts.
VisualDiTPredictor = RGBFramePredictor
