"""Average depth and normal errors against a reference."""

from __future__ import annotations

import numpy as np


class GeometryErrors:
    """``depth_abs_rel``: mean ``|d - d*| / d*`` after scaling ``d`` by the median ratio (a
    teacher's metric scale is an estimate; the shape is what is compared). ``normal_deg``: mean
    angle between unit normals. Both over trusted pixels."""

    @staticmethod
    def depth_abs_rel(predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
        scale = np.median(truth[valid] / predicted[valid])
        return float(np.mean(np.abs(predicted[valid] * scale - truth[valid]) / truth[valid]))

    @staticmethod
    def normal_deg(predicted: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> float:
        cosine = np.clip((predicted[valid] * truth[valid]).sum(-1), -1.0, 1.0)
        return float(np.degrees(np.arccos(cosine)).mean())
