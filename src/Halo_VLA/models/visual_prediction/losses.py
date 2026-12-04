"""Image losses and the config factory used by the frame predictor (the flow loss is in ``mean_flow``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F



# Perceptual loss (VGG feature matching)
class _VGGPerceptualLoss(nn.Module):
    """Lightweight VGG-based perceptual loss using relu1_2 and relu2_2 features."""

    def __init__(self):
        super().__init__()
        # Download ImageNet VGG-16 weights (older torchvision uses the "pretrained" flag).
        try:
            import torchvision.models as tvm
            vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1)
        except TypeError:
            import torchvision.models as tvm
            vgg = tvm.vgg16(pretrained=True)
        # Keep only the layers up to relu1_2 and relu2_2, frozen.
        features = vgg.features
        self.slice1 = nn.Sequential(*list(features.children())[:4]).eval()
        self.slice2 = nn.Sequential(*list(features.children())[4:9]).eval()
        for p in self.parameters():
            p.requires_grad_(False)
        # VGG expects ImageNet-normalised input.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 1. Normalise both images. 2. Compare features after each of the two slices.
        pred_n, tgt_n = self._norm(pred.clamp(0, 1)), self._norm(target.clamp(0, 1))
        f1_p, f1_t = self.slice1(pred_n), self.slice1(tgt_n)
        f2_p, f2_t = self.slice2(f1_p),   self.slice2(f1_t)
        return F.mse_loss(f1_p, f1_t) + F.mse_loss(f2_p, f2_t)


# Module-level singleton - built lazily so import doesn't trigger torchvision download.
_vgg_loss: Optional[_VGGPerceptualLoss] = None


def _get_vgg_loss(device: torch.device) -> _VGGPerceptualLoss:
    global _vgg_loss
    if _vgg_loss is None:
        # Returns None when the weights cannot be loaded, so training continues without this term.
        try:
            _vgg_loss = _VGGPerceptualLoss()
        except Exception:
            return None  # type: ignore[return-value]
    return _vgg_loss.to(device)


# SSIM loss
def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """1 - SSIM, averaged over the batch. pred/target in [0, 1], shape [B, C, H, W]."""
    # 1. Stability constants from the SSIM paper.
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    # 2. A Gaussian window, applied to each colour channel separately.
    sigma = 1.5
    coords = torch.arange(window_size, dtype=pred.dtype, device=pred.device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g.unsqueeze(1) * g.unsqueeze(0)).unsqueeze(0).unsqueeze(0)  # [1, 1, W, W]
    C = pred.size(1)
    kernel = kernel.expand(C, 1, window_size, window_size).contiguous()
    pad = window_size // 2

    # 3. Local means, variances and covariance.
    def mu(x):
        return F.conv2d(x, kernel, padding=pad, groups=C)

    mu_p, mu_t = mu(pred), mu(target)
    mu_p2, mu_t2, mu_pt = mu_p ** 2, mu_t ** 2, mu_p * mu_t
    sigma_p2  = mu(pred   ** 2) - mu_p2
    sigma_t2  = mu(target ** 2) - mu_t2
    sigma_pt  = mu(pred * target) - mu_pt

    # 4. SSIM map; the loss is 1 minus its mean.
    ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
               ((mu_p2 + mu_t2 + C1) * (sigma_p2 + sigma_t2 + C2))
    return 1.0 - ssim_map.mean()


def make_dit_config(
    base_config: Any,
    in_channels: int,
    out_channels: Optional[int] = None,
) -> SimpleNamespace:
    """Config namespace for a :class:`DiT`, filling in defaults for missing ``dit_*`` fields.

    Args:
        base_config: usually a ``HaloVLMConfig``.
        in_channels: input channels (3 for RGB).
        out_channels: output channels; ``in_channels`` when ``None``.
    """
    if out_channels is None:
        out_channels = in_channels
    return SimpleNamespace(
        dit_in_channels=in_channels,
        dit_out_channels=out_channels,
        dit_patch_size=getattr(base_config, "dit_patch_size", getattr(base_config, "patch_size", 4)),
        dit_hidden_size=getattr(base_config, "dit_hidden_size", getattr(base_config, "emb_dim", 768)),
        dit_depth=getattr(base_config, "dit_depth", 12),
        dit_num_heads=getattr(base_config, "dit_num_heads", 12),
        dit_mlp_ratio=getattr(base_config, "dit_mlp_ratio", 4.0),
        dit_max_resolution=getattr(base_config, "dit_max_resolution", 256),
        emb_dim=base_config.emb_dim,
        dit_time_freq_dim=getattr(base_config, "dit_time_freq_dim", 256),
    )


def F_func_temporal(v_frames: torch.Tensor) -> torch.Tensor:
    """L2 difference between consecutive predicted velocity fields [B, F, C, H, W]."""
    return F.mse_loss(v_frames[:, 1:], v_frames[:, :-1])
