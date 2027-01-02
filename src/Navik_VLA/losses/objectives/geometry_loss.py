"""Losses on predicted depth and normals, applied to the clean estimate of the geometry channels."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from Navik_VLA.data.generation.geometry_encoding import decode_depth
from Navik_VLA.losses.objectives.multi_scale_derivative_loss import MultiScaleDerivativeLoss

#: Assumed focal length in image widths; MoGe's estimates on DROID frames are 0.5 to 0.9.
ASSUMED_FOCAL_WIDTHS = 0.6


class GeometryLoss(nn.Module):
    """Depth, normal and depth-normal consistency terms, all restricted to pixels the teacher trusts.

    - **depth**: L1 on encoded log-depth, plus L1 on its spatial gradient so depth edges stay sharp.
    - **depth multi-scale**: first and second derivatives at several scales
      (:class:`MultiScaleDerivativeLoss`), the Depth Pro recipe against blurred edges.
    - **normal**: ``1 - cos`` between predicted and teacher normals.
    - **normal multi-scale**: the same derivative matching on the normal components, so creases
      (where the surface turns) stay sharp too.
    - **consistency**: normals derived from the *predicted* depth must agree with the *predicted*
      normals. It ties the two outputs to one surface, which is what makes the pair a stronger
      signal for scene structure than either alone.

    Args:
        depth_weight, gradient_weight, normal_weight, consistency_weight: term weights; 0 turns one off.
        depth_multiscale_weight, normal_multiscale_weight: weights of the multi-scale terms.
        multiscale_levels: scales of the multi-scale terms.
        has_depth, has_normal: which of the two the world model predicts; the channels hold
            depth first, then the three normal components, whichever are present.
    """

    def __init__(
        self,
        depth_weight: float = 1.0,
        gradient_weight: float = 0.5,
        normal_weight: float = 1.0,
        consistency_weight: float = 0.1,
        depth_multiscale_weight: float = 0.5,
        normal_multiscale_weight: float = 0.5,
        multiscale_levels: int = 4,
        has_depth: bool = True,
        has_normal: bool = True,
    ) -> None:
        super().__init__()
        if not (has_depth or has_normal):
            raise ValueError("GeometryLoss needs depth, normals or both")
        self.has_depth, self.has_normal = has_depth, has_normal
        self.depth_multiscale_weight = depth_multiscale_weight
        self.normal_multiscale_weight = normal_multiscale_weight
        self.depth_derivatives = MultiScaleDerivativeLoss(multiscale_levels, laplacian=True)
        # normals are already a derivative of depth, so their own first derivative is the crease
        self.normal_derivatives = MultiScaleDerivativeLoss(multiscale_levels, laplacian=False)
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
        points = torch.stack(
            [(u - width / 2) / focal * z, (v - height / 2) / focal * z, z], dim=1
        )  # [N, 3, H, W]
        along_x = points[..., :-1, 1:] - points[..., :-1, :-1]  # [N, 3, H-1, W-1]
        along_y = points[..., 1:, :-1] - points[..., :-1, :-1]  # [N, 3, H-1, W-1]
        # cross(y, x) points to the camera, like the teacher's normals.
        return F.normalize(torch.cross(along_y, along_x, dim=1), dim=1, eps=1e-6)

    def forward(
        self, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            pred: ``[N, C, H, W]`` predicted geometry: encoded depth (if predicted), then normal
                xyz (if predicted).
            target: the teacher's, same layout.
            valid: ``[N, 1, H, W]`` 1 where the teacher is trusted.

        Returns:
            every term (zero when its target is not predicted) and their weighted sum
            ``loss_geometry``.
        """
        pred, target = pred.float(), target.float()
        zero = pred.new_zeros(())
        terms = dict.fromkeys(
            (
                "loss_depth",
                "loss_depth_grad",
                "loss_depth_multiscale",
                "loss_normal",
                "loss_normal_multiscale",
                "loss_consistency",
            ),
            zero,
        )
        pd = td = pn = tn = None
        if self.has_depth:
            pd, td = pred[:, :1], target[:, :1]  # [N, 1, H, W]
        if self.has_normal:
            pn, tn = pred[:, -3:], target[:, -3:]  # [N, 3, H, W]
        # 1. Depth, its edges, and its derivatives at several scales.
        if pd is not None:
            terms["loss_depth"] = self._masked_mean((pd - td).abs(), valid)
            both_x = valid[..., :, 1:] * valid[..., :, :-1]  # [N, 1, H, W-1]
            both_y = valid[..., 1:, :] * valid[..., :-1, :]  # [N, 1, H-1, W]
            grad_x = ((pd[..., :, 1:] - pd[..., :, :-1]) - (td[..., :, 1:] - td[..., :, :-1])).abs()
            grad_y = ((pd[..., 1:, :] - pd[..., :-1, :]) - (td[..., 1:, :] - td[..., :-1, :])).abs()
            terms["loss_depth_grad"] = self._masked_mean(grad_x, both_x) + self._masked_mean(
                grad_y, both_y
            )
            if self.depth_multiscale_weight > 0:
                terms["loss_depth_multiscale"] = self.depth_derivatives(pd, td, valid)
        # 2. Normals: angle to the teacher's, and their derivatives at several scales.
        if pn is not None:
            unit = F.normalize(pn, dim=1)
            terms["loss_normal"] = self._masked_mean(1.0 - (unit * tn).sum(1, keepdim=True), valid)
            if self.normal_multiscale_weight > 0:
                terms["loss_normal_multiscale"] = self.normal_derivatives(unit, tn, valid)
        # 3. Normals implied by the predicted depth must match the predicted normals.
        if pd is not None and pn is not None and self.consistency_weight > 0:
            implied = self._normals_from_depth(pd)  # [N, 3, H-1, W-1]
            inner = valid[..., :-1, :-1]
            terms["loss_consistency"] = self._masked_mean(
                1.0 - (implied * F.normalize(pn[..., :-1, :-1], dim=1)).sum(1, keepdim=True), inner
            )
        terms["loss_geometry"] = (
            self.depth_weight * terms["loss_depth"]
            + self.gradient_weight * terms["loss_depth_grad"]
            + self.depth_multiscale_weight * terms["loss_depth_multiscale"]
            + self.normal_weight * terms["loss_normal"]
            + self.normal_multiscale_weight * terms["loss_normal_multiscale"]
            + self.consistency_weight * terms["loss_consistency"]
        )
        return terms
