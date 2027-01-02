"""Multi-frame image-prefix encoding helper for NavikVLMVisionMixin."""

from __future__ import annotations

import torch

from Navik_VLA.nn.models.navik_vla.spatiotemporal_frame_context import SpatiotemporalFrameContext
from Navik_VLA.nn.models.vision_encoders import (
    encode_features_and_spatial,
    encode_spatial_features,
)


class NavikVLMImagePrefixEncoder:
    """Encodes image prefixes via native VLM, multi-camera spatial lifter, or plain ViT."""

    @staticmethod
    def encode(
        model,
        images: torch.Tensor,
        num_images: int,
        intr: torch.Tensor | None,
        cam: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """Encode ``num_images`` frames into projected token chunks and update lifting metrics."""
        all_img_proj: list[torch.Tensor] = []
        frame_lifting_metrics: list[dict[str, torch.Tensor]] = []
        if model.vlm is not None and num_images > 0:
            for i in range(num_images):
                all_img_proj.append(model.vlm.encode_images(images[:, i]))  # [B, tok, H_llm]
                if model.vlm.last_lifting_metrics:
                    frame_lifting_metrics.append(dict(model.vlm.last_lifting_metrics))
        elif model.spatial_lifter is not None and num_images > 0:
            n_cam = max(1, getattr(model.config, "num_cameras", 1))
            if n_cam > 1 and num_images % n_cam == 0:
                frames_per_cam = num_images // n_cam
                for t_idx in range(frames_per_cam):
                    idx = [c * frames_per_cam + t_idx for c in range(n_cam)]
                    if model.raw_image_projector is not None:
                        pairs = [encode_features_and_spatial(model.vit_vision_encoder, images[:, j]) for j in idx]
                        raw_list = [tok for tok, _ in pairs]
                        cam_feats = [sp for _, sp in pairs]
                    else:
                        raw_list = None
                        cam_feats = [encode_spatial_features(model.vit_vision_encoder, images[:, j]) for j in idx]
                    spatial = torch.stack(cam_feats, dim=1)  # [B, N_cam, C, H_f, W_f]
                    lift_out = model.spatial_lifter(
                        spatial,
                        intrinsics=None if intr is None else intr[:, idx],
                        cam_to_ego=None if cam is None else cam[:, idx],
                    )
                    all_img_proj.append(model._project_lifted(lift_out, raw_tokens=raw_list))
                    if model.last_lifting_metrics:
                        frame_lifting_metrics.append(dict(model.last_lifting_metrics))
            else:
                for i in range(num_images):
                    all_img_proj.append(
                        model._encode_lifted_single_frame(
                            images[:, i],
                            intrinsics=None if intr is None else intr[:, i : i + 1],
                            cam_to_ego=None if cam is None else cam[:, i : i + 1],
                        )
                    )
                    if model.last_lifting_metrics:
                        frame_lifting_metrics.append(dict(model.last_lifting_metrics))
        else:
            for i in range(num_images):
                feat_i = model.vit_vision_encoder(images[:, i])  # [B, num_patches, C]
                all_img_proj.append(model.image_projector(feat_i))  # [B, num_patches, emb_dim]
        model.last_lifting_metrics = SpatiotemporalFrameContext.mean_metrics(frame_lifting_metrics)
        return all_img_proj
