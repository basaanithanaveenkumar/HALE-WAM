"""Ego frame built from a measured gravity direction."""

from __future__ import annotations

import torch


class GravityAlignedFrame:
    """Turns "where is up in the camera image frame" into a camera-to-ego transform.

    The ego frame sits at the camera centre (a single RGB image cannot tell how high the camera is,
    so no height is invented) with ``x`` forward on the horizontal plane, ``y`` left and ``z`` up.
    """

    @staticmethod
    def cam_to_ego(up_in_camera: torch.Tensor) -> torch.Tensor:
        """``up_in_camera [N, 3]`` (camera axes: x right, y down, z forward) -> ``[N, 4, 4]``."""
        # 1. Unit up vector per frame.
        up = torch.nn.functional.normalize(up_in_camera.float(), dim=-1)  # [N, 3]
        # 2. Forward = the camera's viewing axis flattened onto the horizontal plane.
        optical_axis = torch.tensor([0.0, 0.0, 1.0], device=up.device).expand_as(up)  # [N, 3]
        forward = optical_axis - (optical_axis * up).sum(-1, keepdim=True) * up  # [N, 3]
        # 3. Looking straight up or down has no horizontal forward: use the image's up direction.
        degenerate = forward.norm(dim=-1, keepdim=True) < 1e-4  # [N, 1]
        image_up = torch.tensor([0.0, -1.0, 0.0], device=up.device).expand_as(up)  # [N, 3]
        image_up = image_up - (image_up * up).sum(-1, keepdim=True) * up  # [N, 3]
        forward = torch.where(degenerate, image_up, forward)  # [N, 3]
        forward = torch.nn.functional.normalize(forward, dim=-1)  # [N, 3]
        # 4. Left completes the right-handed (forward, left, up) basis.
        left = torch.linalg.cross(up, forward, dim=-1)  # [N, 3]
        # 5. Rows are the ego axes written in camera coordinates: camera point -> ego point.
        transform = torch.eye(4, device=up.device).repeat(up.size(0), 1, 1)  # [N, 4, 4]
        transform[:, :3, :3] = torch.stack([forward, left, up], dim=1)  # [N, 3, 3]
        return transform
