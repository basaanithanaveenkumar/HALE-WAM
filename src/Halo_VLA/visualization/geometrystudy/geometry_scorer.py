"""Depth and normal error of a sampled 7-channel frame against the teacher's labels."""

from __future__ import annotations

import torch

from Halo_VLA.data_gen.geometry_encoding import decode_depth


class GeometryScorer:
    """Two numbers per frame, both over the pixels the teacher is trusted on.

    * ``depth_abs_rel``: mean ``|predicted - label| / label`` of the metric depth (lower is better);
    * ``normal_deg``: mean angle in degrees between predicted and labelled normals (lower is better).
    """

    @staticmethod
    def score(sample: torch.Tensor, label: torch.Tensor, valid: torch.Tensor) -> tuple[float, float]:
        """Score one frame.

        Args:
            sample: ``[7, H, W]`` model output (RGB, encoded depth, normal xyz).
            label: ``[4, H, W]`` encoded log-depth and normals from the teacher.
            valid: ``[1, H, W]`` 1 where the label is trusted.

        Returns:
            ``(depth_abs_rel, normal_deg)``.
        """
        mask = valid[0] > 0.5  # [H, W]
        if not bool(mask.any()):
            return float("nan"), float("nan")
        # 1. Depth in metres, relative error.
        predicted = decode_depth(sample[3])  # [H, W]
        truth = decode_depth(label[0])  # [H, W]
        abs_rel = ((predicted - truth).abs() / truth)[mask].mean().item()
        # 2. Angle between unit normals.
        a = torch.nn.functional.normalize(sample[4:7], dim=0)  # [3, H, W]
        b = torch.nn.functional.normalize(label[1:4], dim=0)  # [3, H, W]
        cosine = (a * b).sum(dim=0).clamp(-1.0, 1.0)  # [H, W]
        return abs_rel, torch.rad2deg(torch.acos(cosine))[mask].mean().item()
