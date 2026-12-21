"""Frozen DINOv2 teacher encoder extracting patch-level spatial targets for MeanFlow."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoTargetEncoder(nn.Module):
    """Frozen DINOv2 backbone returning normalized patch tokens ``[N, rows * cols, D]``.

    Args:
        model_name: ``timm`` DINOv2 model name (default ``vit_small_patch14_dinov2``).
        pretrained: load pretrained weights when available; falls back to random init if offline.
        img_size: square input size expected by the DINOv2 backbone (must be divisible by patch size 14).
        backbone: optional pre-built backbone (useful for deterministic unit tests).
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2",
        pretrained: bool = True,
        img_size: int = 224,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.img_size = int(img_size)
        if backbone is not None:
            self.backbone = backbone
        else:
            self.backbone = self._load_backbone(model_name, pretrained, self.img_size)
        self.embed_dim = int(getattr(self.backbone, "embed_dim", 384))
        self.num_prefix_tokens = int(getattr(self.backbone, "num_prefix_tokens", 1))
        self.backbone.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def _load_backbone(model_name: str, pretrained: bool, img_size: int) -> nn.Module:
        try:
            return timm.create_model(model_name, pretrained=pretrained, img_size=img_size)
        except Exception as err:
            if not pretrained:
                raise
            logger.warning(
                "Could not load pretrained {} ({}); falling back to uninitialized DINOv2 weights",
                model_name,
                err,
            )
            return timm.create_model(model_name, pretrained=False, img_size=img_size)

    def train(self, mode: bool = True) -> DinoTargetEncoder:
        """Keep the DINOv2 teacher permanently in eval mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
        """``rgb [N, 3, H, W]`` in ``[0, 1]`` -> normalized patch tokens ``[N, rows * cols, D]``."""
        x = rgb.float()
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean.to(device=x.device, dtype=x.dtype)) / self.std.to(device=x.device, dtype=x.dtype)
        feats = self.backbone.forward_features(x)  # [N, prefix + P, D]
        patch_tokens = feats[:, self.num_prefix_tokens :, :]  # [N, P, D]
        side = int(patch_tokens.size(1) ** 0.5)
        grid = patch_tokens.transpose(1, 2).reshape(x.size(0), self.embed_dim, side, side)  # [N, D, side, side]
        if (side, side) != (rows, cols):
            grid = F.interpolate(grid, size=(rows, cols), mode="bilinear", align_corners=False)  # [N, D, rows, cols]
        aligned = grid.flatten(2).transpose(1, 2).contiguous()  # [N, rows * cols, D]
        return F.layer_norm(aligned, (self.embed_dim,)).detach()
