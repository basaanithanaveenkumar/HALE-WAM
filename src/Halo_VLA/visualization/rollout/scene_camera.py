"""Re-render a recorded episode from any camera, sharper than the policy's view."""

from __future__ import annotations

import mujoco
import numpy as np


class SceneCamera:
    """Args:
    model, data: the simulator's MuJoCo objects; ``data`` is overwritten while rendering.
    cameras: camera names in the scene.
    size: width and height of each picture.
    """

    def __init__(self, model, data, cameras: list[str], size: int = 620) -> None:
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, size)
        model.vis.global_.offheight = max(model.vis.global_.offheight, size)
        self.model, self.data, self.cameras = model, data, cameras
        self._renderer = mujoco.Renderer(model, size, size)

    def close(self) -> None:
        """Free the OpenGL context now; left to interpreter exit it raises."""
        self._renderer.close()

    def views(self, position: np.ndarray) -> list[np.ndarray]:
        """One picture per camera of the scene posed at ``position`` (``qpos``)."""
        self.data.qpos[:] = position
        mujoco.mj_forward(self.model, self.data)
        pictures = []
        for camera in self.cameras:
            self._renderer.update_scene(self.data, camera=camera)
            pictures.append(self._renderer.render().copy())
        return pictures
