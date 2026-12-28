"""DySample: Learning to Upsample by Learning to Sample Points (ICCV 2023).

Pure-PyTorch ``lp`` style with dynamic scope, ``pixel_shuffle`` sub-pixel
offsets, and ``F.grid_sample``. Zero-initialized offset and scope projections
preserve smooth near-identity bilinear sampling at initialization while
supporting forward-mode AD (``jvp``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class DySample(nn.Module):
    """Content-adaptive point-sampling upsampler without dynamic convolutions."""

    def __init__(
        self,
        in_channels: int,
        scale: int = 2,
        groups: int = 4,
        scope_init: float = 0.25,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if scale < 1:
            raise ValueError(f"scale must be >= 1, got {scale}")
        if groups < 1:
            raise ValueError(f"groups must be >= 1, got {groups}")
        if in_channels % groups != 0:
            raise ValueError(
                f"in_channels ({in_channels}) must be divisible by groups ({groups})"
            )

        self.in_channels = int(in_channels)
        self.scale = int(scale)
        self.groups = int(groups)
        self.scope_init = float(scope_init)

        offset_channels = 2 * self.groups * (self.scale**2)
        self.offset_proj = nn.Conv2d(self.in_channels, offset_channels, kernel_size=1)
        self.scope_proj = nn.Conv2d(self.in_channels, offset_channels, kernel_size=1)
        nn.init.zeros_(self.offset_proj.weight)
        if self.offset_proj.bias is not None:
            nn.init.zeros_(self.offset_proj.bias)
        nn.init.zeros_(self.scope_proj.weight)
        if self.scope_proj.bias is not None:
            nn.init.zeros_(self.scope_proj.bias)

        self.last_offset_norm: Tensor | None = None
        self.last_offset_std: Tensor | None = None
        self.last_scope_mean: Tensor | None = None

    def _build_base_grid(
        self,
        height: int,
        width: int,
        out_h: int,
        out_w: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Build base sampling coordinates in ``[-1, 1]`` for ``F.grid_sample``."""
        step_y = height / max(out_h, 1)
        step_x = width / max(out_w, 1)
        y_coords = (torch.arange(out_h, device=device, dtype=dtype) + 0.5) * step_y  # (out_h,)
        x_coords = (torch.arange(out_w, device=device, dtype=dtype) + 0.5) * step_x  # (out_w,)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")  # (out_h, out_w)
        norm_x = 2.0 * grid_x / max(width, 1) - 1.0  # (out_h, out_w)
        norm_y = 2.0 * grid_y / max(height, 1) - 1.0  # (out_h, out_w)
        return torch.stack((norm_x, norm_y), dim=-1)  # (out_h, out_w, 2)

    def _record_stats(self, offset: Tensor, scope: Tensor) -> None:
        """Cache detached scalar diagnostics outside functorch jvp."""
        if not torch._C._functorch.is_functorch_wrapped_tensor(offset):
            offset_det = offset.detach().float()  # (B, 2*G*s^2, H, W)
            self.last_offset_norm = offset_det.abs().mean()  # ()
            self.last_offset_std = offset_det.std(unbiased=False)  # ()
            self.last_scope_mean = scope.detach().float().mean()  # ()

    def forward(self, features: Tensor, size: tuple[int, int] | None = None) -> Tensor:
        """Upsample ``features (B, C, H, W)`` using learned sub-pixel point-sampling offsets."""
        batch, channels, height, width = features.shape
        out_h, out_w = (height * self.scale, width * self.scale) if size is None else (int(size[0]), int(size[1]))

        # Step 1: predict dynamic scope and raw per-sub-pixel offsets.
        scope = self.scope_proj(features).sigmoid() * (2.0 * self.scope_init)  # (B, 2*G*s^2, H, W)
        raw_offset = self.offset_proj(features)  # (B, 2*G*s^2, H, W)
        offset = raw_offset * scope  # (B, 2*G*s^2, H, W)
        self._record_stats(offset, scope)

        # Step 2: pixel-shuffle s^2 sub-pixel offsets so each output position has distinct (dx, dy).
        offset_ps = F.pixel_shuffle(offset, self.scale)  # (B, 2*G, s*H, s*W)
        offset_ps = offset_ps.reshape(batch * self.groups, 2, height * self.scale, width * self.scale)  # (B*G, 2, s*H, s*W)

        # Step 3: build base grid once and resample offsets only if target size differs from s*(H, W).
        base_grid = self._build_base_grid(
            height, width, out_h, out_w, device=features.device, dtype=features.dtype
        )  # (out_h, out_w, 2)
        base_grid_b = base_grid.unsqueeze(0).expand(batch * self.groups, -1, -1, -1)  # (B*G, out_h, out_w, 2)
        if (height * self.scale, width * self.scale) != (out_h, out_w):
            offset_up = F.grid_sample(
                offset_ps, base_grid_b, mode="bilinear", padding_mode="border", align_corners=False
            )  # (B*G, 2, out_h, out_w)
        else:
            offset_up = offset_ps  # (B*G, 2, out_h, out_w)

        # Step 4: normalize pixel offsets to [-1, 1] without host-to-device tensor allocations.
        norm_dx = offset_up[:, 0] * (2.0 / max(width, 1))  # (B*G, out_h, out_w)
        norm_dy = offset_up[:, 1] * (2.0 / max(height, 1))  # (B*G, out_h, out_w)
        coords = base_grid_b + torch.stack((norm_dx, norm_dy), dim=-1)  # (B*G, out_h, out_w, 2)

        # Step 5: sample each channel group via pure-PyTorch bilinear grid_sample.
        grouped_feat = features.reshape(batch * self.groups, channels // self.groups, height, width)  # (B*G, C/G, H, W)
        sampled = F.grid_sample(
            grouped_feat, coords, mode="bilinear", padding_mode="border", align_corners=False
        )  # (B*G, C/G, out_h, out_w)
        return sampled.reshape(batch, channels, out_h, out_w)  # (B, C, out_h, out_w)
