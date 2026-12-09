"""Losses on predicted depth and normals, applied to the clean estimate of the geometry channels."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from Halo_VLA.data_gen.geometry_encoding import decode_depth

#: Assumed focal length in image widths; MoGe's estimates on DROID frames are 0.5 to 0.9.
ASSUMED_FOCAL_WIDTHS = 0.6


class GeometryLoss(nn.Module):
    """Depth, normal and depth-normal consistency terms, all restricted to pixels the teacher trusts.

    - **depth**: L1 on encoded log-depth, plus L1 on its spatial gradient so depth edges stay sharp.
    - **normal**: ``1 - cos`` between predicted and teacher normals.
    - **consistency**: normals derived from the *predicted* depth must agree with the *predicted*
      normals. It ties the two outputs to one surface, which is what makes the pair a stronger
      signal for scene structure than either alone.

    Args:
        depth_weight, gradient_weight, normal_weight, consistency_weight: term weights; 0 turns one off.
    """

    def __init__(
        self,
        depth_weight: float = 1.0,
        gradient_weight: float = 0.5,
        normal_weight: float = 1.0,
        consistency_weight: float = 0.1,
    ) -> None:
        super().__init__()
        self.depth_weight = depth_weight
        self.gradient_weight = gradient_weight
        self.normal_weight = normal_weight
        self.consistency_weight = consistency_weight

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean of ``values`` over the pixels where ``mask`` is 1 (0 when there are none)."""
        return (values * mask).sum() / mask.sum().clamp(min=1.0)

    @staticmethod
    def _normals_from_depth(depth_enc: torch.Tensor) -> torch.Tensor:
        """Unit normals ``[N, 3, H-1, W-1]`` from encoded depth ``[N, 1, H, W]`` with a pinhole camera."""
        n, _, height, width = depth_enc.shape
        z = decode_depth(depth_enc)[:, 0]  # [N, H, W] metres
        focal = ASSUMED_FOCAL_WIDTHS * width
        v, u = torch.meshgrid(
            torch.arange(height, device=z.device, dtype=z.dtype),
            torch.arange(width, device=z.device, dtype=z.dtype),
            indexing="ij",
        )  # [H, W] each
        points = torch.stack([(u - width / 2) / focal * z, (v - height / 2) / focal * z, z], dim=1)  # [N, 3, H, W]
        along_x = points[..., :-1, 1:] - points[..., :-1, :-1]  # [N, 3, H-1, W-1]
        along_y = points[..., 1:, :-1] - points[..., :-1, :-1]  # [N, 3, H-1, W-1]
        # cross(y, x) points to the camera, like the teacher's normals.
        return F.normalize(torch.cross(along_y, along_x, dim=1), dim=1, eps=1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            pred: ``[N, 4, H, W]`` predicted geometry (encoded depth, then normal xyz).
            target: ``[N, 4, H, W]`` teacher geometry.
            valid: ``[N, 1, H, W]`` 1 where the teacher is trusted.

        Returns:
            ``loss_depth``, ``loss_depth_grad``, ``loss_normal``, ``loss_consistency`` and their
            weighted sum ``loss_geometry``.
        """
        pred, target = pred.float(), target.float()
        pd, pn = pred[:, :1], pred[:, 1:]  # [N, 1, H, W], [N, 3, H, W]
        td, tn = target[:, :1], target[:, 1:]
        zero = pred.new_zeros(())
        # 1. Depth, and its edges: a gradient only counts where both neighbours are trusted.
        depth = self._masked_mean((pd - td).abs(), valid)
        both_x = valid[..., :, 1:] * valid[..., :, :-1]  # [N, 1, H, W-1]
        both_y = valid[..., 1:, :] * valid[..., :-1, :]  # [N, 1, H-1, W]
        grad_x = ((pd[..., :, 1:] - pd[..., :, :-1]) - (td[..., :, 1:] - td[..., :, :-1])).abs()
        grad_y = ((pd[..., 1:, :] - pd[..., :-1, :]) - (td[..., 1:, :] - td[..., :-1, :])).abs()
        gradient = self._masked_mean(grad_x, both_x) + self._masked_mean(grad_y, both_y)
        # 2. Normals: angle to the teacher's.
        normal = self._masked_mean(1.0 - (F.normalize(pn, dim=1) * tn).sum(1, keepdim=True), valid)
        # 3. Normals implied by the predicted depth must match the predicted normals.
        consistency = zero
        if self.consistency_weight > 0:
            implied = self._normals_from_depth(pd)  # [N, 3, H-1, W-1]
            inner = valid[..., :-1, :-1]
            consistency = self._masked_mean(1.0 - (implied * F.normalize(pn[..., :-1, :-1], dim=1)).sum(1, keepdim=True), inner)
        total = (
            self.depth_weight * depth
            + self.gradient_weight * gradient
            + self.normal_weight * normal
            + self.consistency_weight * consistency
        )
        return {
            "loss_depth": depth,
            "loss_depth_grad": gradient,
            "loss_normal": normal,
            "loss_consistency": consistency,
            "loss_geometry": total,
        }
