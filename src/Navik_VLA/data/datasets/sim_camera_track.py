"""Per-camera episode track container for simulation behavior cloning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from Navik_VLA.data.camera import CameraCalibration


@dataclass
class SimCameraTrack:
    """Per-camera rendered frames, geometry, poses, and calibration for one episode."""

    frames: list[torch.Tensor]
    grays: list[np.ndarray]
    depth: np.ndarray
    normal: np.ndarray
    valid: np.ndarray
    cam_poses: np.ndarray
    calibration: CameraCalibration | None = None
