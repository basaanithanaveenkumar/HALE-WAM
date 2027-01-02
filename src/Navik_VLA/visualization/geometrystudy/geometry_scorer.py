"""Depth and normal error of a sampled frame against the teacher's labels."""

from __future__ import annotations

import torch

from Navik_VLA.data.generation.geometry_encoding import decode_depth
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets


class GeometryScorer:
    """Two numbers per frame, both over the pixels the teacher is trusted on.

    * ``depth_abs_rel``: mean ``|predicted - label| / label`` of the metric depth (lower is better);
    * ``normal_deg``: mean angle in degrees between predicted and labelled normals (lower is better).

    A target the model does not predict scores ``nan``.
    """

    @staticmethod
    def score(
        sample: torch.Tensor, label: torch.Tensor, valid: torch.Tensor, targets: WorldModelTargets
    ) -> tuple[float, float]:
        """Score one frame.

        Args:
            sample: ``[C, H, W]`` model output, stacked as ``targets`` says.
            label: ``[4, H, W]`` encoded log-depth and normals from the teacher.
            valid: ``[1, H, W]`` 1 where the label is trusted.
            targets: what the model predicts.

        Returns:
            ``(depth_abs_rel, normal_deg)``.
        """
        mask = valid[0] > 0.5  # [H, W]
        nan = float("nan")
        if not bool(mask.any()):
            return nan, nan
        abs_rel = angle = nan
        # 1. Depth in metres, relative error.
        if "depth" in targets.names:
            predicted = decode_depth(sample[targets.slice("depth")][0])  # [H, W]
            truth = decode_depth(label[0])  # [H, W]
            abs_rel = ((predicted - truth).abs() / truth)[mask].mean().item()
        # 2. Angle between unit normals.
        if "normal" in targets.names:
            a = torch.nn.functional.normalize(sample[targets.slice("normal")], dim=0)  # [3, H, W]
            b = torch.nn.functional.normalize(label[1:4], dim=0)  # [3, H, W]
            cosine = (a * b).sum(dim=0).clamp(-1.0, 1.0)  # [H, W]
            angle = torch.rad2deg(torch.acos(cosine))[mask].mean().item()
        return abs_rel, angle
