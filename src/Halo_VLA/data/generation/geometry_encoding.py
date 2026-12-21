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
    """Normalised log-depth (any shape) -> metric depth in metres (clamped before exp to prevent spikes)."""
    safe = encoded.clamp(-4.0, 4.0)
    return torch.exp(safe * LOG_DEPTH_SCALE + LOG_DEPTH_CENTER).clamp(MIN_DEPTH_M, MAX_DEPTH_M)


def depth_to_display(encoded: torch.Tensor, mean: tuple, std: tuple) -> torch.Tensor:
    """Encoded log-depth ``[B, 1, H, W]`` -> a colour picture ``[B, 3, H, W]`` normalised with
    ``mean``/``std`` like the camera frames, so tools that draw RGB frames can draw depth: near is
    warm (yellow), far is cool (purple), on a fixed scale so frames are comparable."""
    t = ((encoded.float() + 2.0) / 4.0).clamp(0, 1)  # encoded depth spans about -2 .. 2
    # a three-stop gradient: yellow (near) -> magenta -> deep blue (far)
    stops = torch.tensor(
        [[0.99, 0.91, 0.15], [0.80, 0.18, 0.55], [0.11, 0.06, 0.40]], device=encoded.device
    )
    low = (t * 2).clamp(0, 1)
    high = (t * 2 - 1).clamp(0, 1)
    colour = torch.where(
        t <= 0.5,
        stops[0][None, :, None, None] * (1 - low) + stops[1][None, :, None, None] * low,
        stops[1][None, :, None, None] * (1 - high) + stops[2][None, :, None, None] * high,
    )
    mean_t = torch.tensor(mean, device=encoded.device)[None, :, None, None]
    std_t = torch.tensor(std, device=encoded.device)[None, :, None, None]
    return (colour - mean_t) / std_t
