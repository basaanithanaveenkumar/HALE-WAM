"""Where one arm lives inside the MuJoCo state vectors."""

from __future__ import annotations

import mujoco


class Arm:
    """Indices of the six joints, the gripper actuator and the tool site of one arm.

    Args:
        model: the compiled scene.
        side: ``"left"`` or ``"right"``.
    """

    JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")

    def __init__(self, model: mujoco.MjModel, side: str) -> None:
        self.side = side
        joints = [model.joint(f"{side}/{name}") for name in self.JOINTS]
        self.qadr = [int(j.qposadr[0]) for j in joints]
        self.vadr = [int(j.dofadr[0]) for j in joints]
        self.ctrl = [model.actuator(f"{side}/{name}").id for name in self.JOINTS]
        self.grip = model.actuator(f"{side}/gripper").id
        self.site = model.site(f"{side}/gripper").id
        self.limits = model.jnt_range[[j.id for j in joints]]  # [6, 2]
