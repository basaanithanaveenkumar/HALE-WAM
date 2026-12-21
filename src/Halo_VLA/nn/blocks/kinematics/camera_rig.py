"""One camera: its lens and where it is mounted."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

#: MuJoCo cameras look along -z with y up; OpenCV cameras look along +z with y down
MUJOCO_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


@dataclass(frozen=True)
class CameraRig:
    """A pinhole camera in OpenCV convention (x right, y down, z forward), in metres.

    Args:
        key: the dataset's camera key, for example ``observation.images.wrist_image_left``.
        name: the simulator's camera name.
        intrinsics: ``K [3, 3]`` for ``size x size`` images.
        size: image side in pixels.
        mount: ``"static"`` (fixed in the world) or ``"moving"`` (on a robot link: it moves when
            the joints move, like a wrist camera).
        body: the link the camera is fixed to (``"world"`` for a static camera).
        body_from_camera: ``[4, 4]`` camera pose in that link's frame.
    """

    key: str
    name: str
    intrinsics: list[list[float]]
    size: int
    mount: str
    body: str
    body_from_camera: list[list[float]] = field(default_factory=lambda: np.eye(4).tolist())

    def __post_init__(self) -> None:
        if self.mount not in ("static", "moving"):
            raise ValueError(f"mount must be static or moving, got {self.mount!r}")

    @classmethod
    def from_mujoco(cls, model, camera: str, key: str, size: int) -> CameraRig:
        """Read a MuJoCo camera: its vertical field of view and the body it hangs on."""
        import mujoco

        cid = model.camera(camera).id
        focal = size / 2 / np.tan(np.radians(model.cam_fovy[cid]) / 2)
        intrinsics = [[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]]
        body_id = int(model.cam_bodyid[cid])
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.cam_quat[cid])
        pose = np.eye(4)
        pose[:3, :3] = rotation.reshape(3, 3) @ MUJOCO_TO_OPENCV
        pose[:3, 3] = model.cam_pos[cid]
        mount = "static" if body_id == 0 else "moving"
        body = "world" if body_id == 0 else model.body(body_id).name
        return cls(key, camera, intrinsics, size, mount, body, pose.tolist())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CameraRig:
        return cls(**data)
