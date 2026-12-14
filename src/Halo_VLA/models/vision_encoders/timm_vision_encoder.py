"""Timm vision encoders (FastViT, ConvNeXt, EVA-02, etc.) with spatial feature maps."""

from __future__ import annotations

import torch
import torch.nn as nn

from .hf_vision_encoder import DATASET_MEAN, DATASET_STD


class TimmVisionEncoder(nn.Module):
    """Wrap any ``timm`` vision backbone (e.g. ``fastvit_t8``, ``fastvit_sa12``) for VLA + lifting.

    Uses ``features_only=True`` so every encoder exposes both flattened patch tokens
    ``(B, H*W, C)`` and 2D spatial feature maps ``(B, C, H, W)`` for 2D -> 3D lifting.
    """

    def __init__(
        self,
        model_name: str,
        img_size: int = 224,
        freeze: bool = True,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        import timm

        self.model_name = model_name
        self.img_size = img_size
        self.frozen = freeze
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(-1,),
        )
        cfg = getattr(self.model, "default_cfg", {}) or {}
        mean = cfg.get("mean", DATASET_MEAN)
        std = cfg.get("std", DATASET_STD)
        scale = torch.tensor(DATASET_STD, dtype=torch.float32) / torch.tensor(std, dtype=torch.float32)
        shift = (
            torch.tensor(DATASET_MEAN, dtype=torch.float32) - torch.tensor(mean, dtype=torch.float32)
        ) / torch.tensor(std, dtype=torch.float32)
        self.register_buffer("scale", scale.view(1, 3, 1, 1), persistent=False)
        self.register_buffer("shift", shift.view(1, 3, 1, 1), persistent=False)

        self._output_dim = int(self.model.feature_info.channels()[-1])
        if freeze:
            self.model.requires_grad_(False)
            self.model.eval()

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def train(self, mode: bool = True) -> TimmVisionEncoder:
        super().train(mode)
        if self.frozen:
            self.model.eval()
        return self

    def forward_spatial(self, images: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H_px, W_px)`` -> ``(B, C, H_f, W_f)`` spatial feature map."""
        x = images * self.scale + self.shift
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            feat = self.model(x)[-1].float()  # [B, C, H_f, W_f]
        return feat

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H_px, W_px)`` -> ``(B, H_f * W_f, C)`` flattened tokens."""
        feat = self.forward_spatial(images)
        return feat.flatten(2).transpose(1, 2).contiguous()  # [B, N, C]
