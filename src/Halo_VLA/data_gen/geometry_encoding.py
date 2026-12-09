"""How metric depth is turned into a network-friendly channel and back.

Metric depth spans 0.3 m to tens of metres, so the world model predicts ``log(depth)``, shifted
and scaled to roughly ``[-2, 2]`` like the normalised RGB channels it is generated with.
"""

from __future__ import annotations

import numpy as np
import torch

#: ``log(metres)`` of a typical tabletop scene, and the spread that maps its range to about +-1.5.
LOG_DEPTH_CENTER = 0.5
LOG_DEPTH_SCALE = 0.6
#: Depths are clamped here before the log, so a stray far pixel cannot dominate the target.
MIN_DEPTH_M = 0.05
MAX_DEPTH_M = 50.0


def encode_depth(depth_m: np.ndarray) -> np.ndarray:
    """Metric depth ``[..., H, W]`` in metres -> normalised log-depth, same shape, float32."""
    clipped = np.clip(depth_m.astype(np.float32), MIN_DEPTH_M, MAX_DEPTH_M)
    return (np.log(clipped) - LOG_DEPTH_CENTER) / LOG_DEPTH_SCALE


def decode_depth(encoded: torch.Tensor) -> torch.Tensor:
    """Normalised log-depth (any shape) -> metric depth in metres."""
    return torch.exp(encoded * LOG_DEPTH_SCALE + LOG_DEPTH_CENTER).clamp(MIN_DEPTH_M, MAX_DEPTH_M)
