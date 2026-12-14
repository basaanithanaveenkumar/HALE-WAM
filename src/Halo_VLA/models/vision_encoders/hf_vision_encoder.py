"""Hugging Face pretrained vision towers (SigLIP, SigLIP2, CLIP, DINOv2, InternViT-300M)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from Halo_VLA.exceptions import HaloVLAConfigError

#: Statistics the VLA datasets normalise images with (``img_mean`` / ``img_std``).
DATASET_MEAN = (0.485, 0.456, 0.406)
DATASET_STD = (0.229, 0.224, 0.225)


class HFVisionEncoder(nn.Module):
    """A pretrained Hugging Face vision tower with spatial 2D map extraction for lifting.

    Supports ``siglip``, ``siglip2``, ``clip``, ``dinov2`` (small/base), and ``internvit``
    (e.g. ``OpenGVLab/InternViT-300M-448px-V2_5``). When frozen, the tower runs without
    gradients and stays in ``eval()`` mode under ``model.train()``.
    """

    def __init__(self, encoder: str, model_id: str, img_size: int, freeze: bool) -> None:
        super().__init__()
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoModel,
            CLIPVisionModel,
            SiglipVisionModel,
        )

        self.encoder = encoder
        self.img_size = img_size

        # 1. Load the tower.
        if encoder == "siglip":
            self.model = SiglipVisionModel.from_pretrained(model_id)
        elif encoder == "clip":
            self.model = CLIPVisionModel.from_pretrained(model_id)
        elif encoder in {"internvit", "internvit_300m"}:
            self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
        else:
            cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            if hasattr(cfg, "vision_config") and not hasattr(cfg, "hidden_size"):
                self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).vision_model
            else:
                self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True)

        native = int(getattr(self.model.config, "image_size", img_size))
        self.native_img_size = native
        # SigLIP / CLIP have fixed 2D pos embeddings unless interpolated; resize cleanly if needed.
        self._resize_to_native = native != img_size and encoder in {"siglip", "siglip2", "clip", "internvit", "internvit_300m"}
        if encoder in {"siglip", "clip"} and native != img_size and "siglip2" not in encoder:
            # Preserve strict check only if explicit siglip/clip without resize? Allow graceful bilinear resize for InternViT/SigLIP2.
            if encoder in {"siglip", "clip"} and native != img_size:
                raise HaloVLAConfigError(
                    f"{model_id} expects {native}px images but img_size={img_size}; set img_size={native}"
                )

        # 2. Normalisation conversion buffers.
        try:
            proc = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
            mean = getattr(proc, "image_mean", (0.5, 0.5, 0.5))
            std = getattr(proc, "image_std", (0.5, 0.5, 0.5))
        except (OSError, ValueError):
            mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
        scale = torch.tensor(DATASET_STD, dtype=torch.float32) / torch.tensor(std, dtype=torch.float32)
        shift = (
            torch.tensor(DATASET_MEAN, dtype=torch.float32) - torch.tensor(mean, dtype=torch.float32)
        ) / torch.tensor(std, dtype=torch.float32)
        self.register_buffer("scale", scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)

        self.frozen = freeze
        if freeze:
            self.model.requires_grad_(False)
            self.model.eval()

    @property
    def output_dim(self) -> int:
        return int(self.model.config.hidden_size)

    def train(self, mode: bool = True) -> HFVisionEncoder:
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def _run_tower(self, images: torch.Tensor) -> torch.Tensor:
        pixel_values = images * self.scale + self.shift
        if self._resize_to_native:
            pixel_values = F.interpolate(
                pixel_values,
                size=(self.native_img_size, self.native_img_size),
                mode="bilinear",
                align_corners=False,
            )
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            kwargs = {"pixel_values": pixel_values.to(self.model.dtype)}
            if self.encoder in {"siglip2", "dinov2", "dinov2_small", "dinov2_base"}:
                try:
                    out = self.model(**kwargs, interpolate_pos_encoding=True)
                except TypeError:
                    out = self.model(**kwargs)
            else:
                out = self.model(**kwargs)
            return out.last_hidden_state.float()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` -> ``(B, N_tokens, C)``."""
        return self._run_tower(images)

    def forward_spatial(self, images: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` -> ``(B, C, H_f, W_f)`` spatial grid (drops CLS/register tokens)."""
        tokens = self._run_tower(images)
        return tokens_to_spatial_grid(tokens)


def tokens_to_spatial_grid(tokens: torch.Tensor) -> torch.Tensor:
    """Convert ``(B, N, C)`` ViT tokens (possibly with CLS/register prefix) into ``(B, C, H, W)``."""
    b, n, c = tokens.shape
    side = int(math.isqrt(n))
    if side * side == n:
        patch_tokens = tokens
    else:
        # Drop leading [CLS] (+ optional register tokens) to keep the largest square patch grid.
        side = int(math.isqrt(n - 1))
        n_patches = side * side
        patch_tokens = tokens[:, n - n_patches :, :]
    return patch_tokens.transpose(1, 2).reshape(b, c, side, side).contiguous()
