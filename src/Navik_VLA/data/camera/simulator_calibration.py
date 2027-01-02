"""Exact camera geometry read from the simulator (no estimation)."""

from __future__ import annotations

import numpy as np
import torch

from Navik_VLA.data.camera.camera_calibration import CameraCalibration
from Navik_VLA.data.camera.gravity_aligned_frame import GravityAlignedFrame


class SimulatorCalibration:
    """Builds a :class:`CameraCalibration` from a simulated camera's true intrinsics and poses.

    The ego frame is the same gravity-aligned frame GeoCalib gives real footage (origin at the camera,
    ``z`` up), so a lifter trained on simulation and on real video sees one convention.
    """

    @staticmethod
    def from_poses(intrinsics: np.ndarray, world_from_camera: np.ndarray, world_up: np.ndarray | None = None) -> CameraCalibration:
        """``intrinsics [3, 3]``, ``world_from_camera [N, 4, 4]`` (OpenCV axes) -> calibration.

        Args:
            intrinsics: pinhole matrix in the pixels of the image the model sees.
            world_from_camera: camera poses in the world, one per frame.
            world_up: world "up" axis; ``+z`` (MuJoCo) when ``None``.
        """
        up_world = np.array([0.0, 0.0, 1.0]) if world_up is None else np.asarray(world_up, dtype=np.float64)
        rotation = world_from_camera[:, :3, :3]  # [N, 3, 3] camera axes in the world
        up_in_camera = np.einsum("nji,j->ni", rotation, up_world)  # [N, 3] = R^T up
        return CameraCalibration(
            intrinsics=torch.as_tensor(np.asarray(intrinsics, dtype=np.float32)),
            cam_to_ego=GravityAlignedFrame.cam_to_ego(torch.as_tensor(up_in_camera, dtype=torch.float32)),
            source="simulator",
        )
