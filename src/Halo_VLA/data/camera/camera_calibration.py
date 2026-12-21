"""Estimated or recorded camera geometry for a clip of frames."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole intrinsics plus the camera-to-ego pose of every frame.

    Args:
        intrinsics: ``[3, 3]`` pinhole matrix in the pixels of the model's input image
            (shared by all frames of one clip: a fixed lens).
        cam_to_ego: ``[N, 4, 4]`` camera-to-ego transforms, one per frame. The ego frame is
            ``x`` forward, ``y`` left, ``z`` up, as used by the lifters.
        source: where the numbers came from (``"geocalib"``, ``"simulator"``, ``"dataset"``).
    """

    intrinsics: torch.Tensor
    cam_to_ego: torch.Tensor
    source: str

    def __post_init__(self) -> None:
        if tuple(self.intrinsics.shape) != (3, 3):
            raise ValueError(f"intrinsics must be [3, 3], got {tuple(self.intrinsics.shape)}")
        if self.cam_to_ego.ndim != 3 or tuple(self.cam_to_ego.shape[1:]) != (4, 4):
            raise ValueError(f"cam_to_ego must be [N, 4, 4], got {tuple(self.cam_to_ego.shape)}")

    @property
    def num_frames(self) -> int:
        """Number of frames the poses cover."""
        return int(self.cam_to_ego.size(0))
