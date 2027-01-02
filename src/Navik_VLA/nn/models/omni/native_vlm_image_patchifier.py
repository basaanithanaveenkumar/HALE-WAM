"""Image patchification and feature extraction helpers for NativeVLMDecoder."""

from __future__ import annotations

import torch
import torch.nn.functional as F


class NativeVLMImagePatchifier:
    """Handles Qwen3.5 spatiotemporal patchification and SmolVLM2 frame resizing."""

    @staticmethod
    def patchify_qwen3_5(
        x: torch.Tensor,
        patch_size: int,
        merge_size: int,
        temporal_patch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert normalised ``[B, 3, H, W]`` into Qwen3.5 patches and ``grid_thw``."""
        factor = patch_size * merge_size
        h, w = x.shape[-2:]
        rh = max(factor, ((h + factor - 1) // factor) * factor)
        rw = max(factor, ((w + factor - 1) // factor) * factor)
        if (rh, rw) != (h, w):
            x = F.interpolate(x, size=(rh, rw), mode="bilinear", align_corners=False)  # [B, 3, rh, rw]
        b, c, _, _ = x.shape
        gh, gw = rh // patch_size, rw // patch_size
        m, p, tp = merge_size, patch_size, temporal_patch_size
        patches = x.reshape(b, c, gh // m, m, p, gw // m, m, p)  # [B, C, gh/m, m, p, gw/m, m, p]
        patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)  # [B, gh/m, gw/m, m, m, C, p, p]
        flat = (
            patches.unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, tp, -1, -1)
            .reshape(b * gh * gw, c * tp * p * p)
        )  # [B*gh*gw, C*tp*p*p]
        grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long, device=x.device)  # [B, 3]
        return flat, grid_thw

    @staticmethod
    def num_tokens_per_image(
        model_type: str,
        img_size: int,
        v_img_size: int,
        patch_size: int,
        merge_size: int,
        scale_factor: int,
    ) -> int:
        """Compute visual token count emitted per single camera image."""
        if model_type == "qwen3_5":
            factor = patch_size * merge_size
            aligned = max(factor, ((img_size + factor - 1) // factor) * factor)
            gh = aligned // patch_size
            return (gh // merge_size) ** 2
        return ((v_img_size // patch_size) // scale_factor) ** 2

    @classmethod
    def encode_images(cls, decoder, images: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, H, W]`` or ``[B, N_cam, 3, H, W]`` into ``[B, N_tok, hidden_size]``."""
        vit, _, _, _ = decoder._submodules()
        vit_dtype = next(vit.parameters()).dtype
        images_cam = images.unsqueeze(1) if images.dim() == 4 else images  # [B, N_cam, 3, H, W]
        b, n_cam, c, h, w = images_cam.shape
        flat_imgs = images_cam.reshape(b * n_cam, c, h, w)  # [B*N_cam, 3, H, W]
        norm_imgs = (flat_imgs * decoder.scale + decoder.shift).to(vit_dtype)  # [B*N_cam, 3, H, W]
        if decoder.model_type == "qwen3_5":
            flat_patches, grid_thw = cls.patchify_qwen3_5(
                norm_imgs, decoder.patch_size, decoder.merge_size, decoder.temporal_patch_size
            )
            out = decoder.model.get_image_features(flat_patches, grid_thw)
        else:
            resized = F.interpolate(
                norm_imgs, size=(decoder.v_img_size, decoder.v_img_size), mode="bilinear", align_corners=False
            )  # [B*N_cam, 3, S, S]
            out = decoder.model.get_image_features(resized.unsqueeze(1))
        feats = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else out
        if isinstance(feats, (tuple, list)):
            feats = torch.cat([t.reshape(-1, decoder.hidden_size) for t in feats], dim=0)  # [B*N_cam*P, H]
        decoder.last_lifting_metrics = {}
        return feats.reshape(b, -1, decoder.hidden_size).float()  # [B, N_cam*P, H]
