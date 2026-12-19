"""Image losses and the config factory used by the frame predictor (the flow loss is in ``mean_flow``)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F


# SSIM loss
def _ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """1 - SSIM, averaged over the batch. pred/target in [0, 1], shape [B, C, H, W]."""
    # 0. Autocast would run the window convolutions in bf16/fp16. The variances below are a
    #    difference of two near-equal numbers (E[x^2] - E[x]^2), which low precision rounds to a
    #    negative value; the denominator can then reach ~0 and the loss turns inf/NaN.
    with torch.autocast(pred.device.type, enabled=False):
        return _ssim_loss_fp32(pred.float(), target.float(), window_size)


def _ssim_loss_fp32(pred: torch.Tensor, target: torch.Tensor, window_size: int) -> torch.Tensor:
    """The SSIM computation of :func:`_ssim_loss`, always in float32."""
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
    sigma_p2  = (mu(pred   ** 2) - mu_p2).clamp(min=0.0)  # a variance is never negative
    sigma_t2  = (mu(target ** 2) - mu_t2).clamp(min=0.0)
    sigma_pt  = mu(pred * target) - mu_pt

    # 4. SSIM map; the loss is 1 minus its mean.
    ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
               ((mu_p2 + mu_t2 + C1) * (sigma_p2 + sigma_t2 + C2))
    return 1.0 - ssim_map.mean()


def make_dit_config(
    base_config: Any,
    in_channels: int,
    out_channels: Optional[int] = None,
    dino_dim: int = 0,
) -> SimpleNamespace:
    """Config namespace for a :class:`DiT`, filling in defaults for missing ``dit_*`` fields.

    Args:
        base_config: usually a ``HaloVLMConfig``.
        in_channels: input channels (3 for RGB).
        out_channels: output channels; ``in_channels`` when ``None``.
        dino_dim: optional DINOv2 patch-token dimension (0 disables latent DINO branch).
    """
    if out_channels is None:
        out_channels = in_channels
    return SimpleNamespace(
        dit_in_channels=in_channels,
        dit_out_channels=out_channels,
        dit_dino_dim=dino_dim,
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
