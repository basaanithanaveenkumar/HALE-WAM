"""Differentiable forward kinematics of a MuJoCo kinematic tree, in torch."""

from __future__ import annotations

import mujoco
import numpy as np
import torch


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``[B, 3, 3]`` about a fixed unit ``axis [3]`` by ``angle [B]`` (Rodrigues)."""
    k = torch.zeros(3, 3, dtype=angle.dtype, device=angle.device)
    k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
    return eye + s * k + (1 - c) * (k @ k)


class TorchKinematics:
    """World poses of robot links for given joint positions, with gradients.

    MuJoCo places a body at ``parent * (pos, quat)``, then applies each of its joints about
    (hinge) or along (slide) the joint axis, through the joint's anchor, by ``qpos - qpos0``.
    This reproduces that for hinge and slide joints. A body on a free or ball joint (a loose
    object, or a floating base held in place such as the G1 pelvis) keeps its pose from
    ``data``, and the bodies below it follow their own joints from there.

    Args:
        model: the MuJoCo model.
        joints: names of the joints whose positions are inputs, in input order (for example the
            actuated joints, in action order).
        data: optional ``MjData`` whose pose is used for bodies the inputs do not move.
    """

    def __init__(self, model, joints: list[str], data=None) -> None:
        self.model = model
        data = data if data is not None else mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        self.joint_ids = [model.joint(name).id for name in joints]
        self._input_of = {j: i for i, j in enumerate(self.joint_ids)}
        self._rest = torch.tensor(data.qpos.copy(), dtype=torch.float64)
        self._fixed_world = torch.tensor(np.stack([self._pose(data.xpos[b], data.xmat[b]) for b in range(model.nbody)]))
        self._local = torch.tensor(np.stack([self._local_pose(b) for b in range(model.nbody)]))

    @staticmethod
    def _pose(position, matrix) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(matrix).reshape(3, 3)
        pose[:3, 3] = position
        return pose

    def _local_pose(self, body: int) -> np.ndarray:
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, self.model.body_quat[body])
        return self._pose(self.model.body_pos[body], rotation)

    def body_poses(self, joint_positions: torch.Tensor, bodies: list[int]) -> torch.Tensor:
        """World poses ``[B, len(bodies), 4, 4]`` for ``joint_positions [B, J]``."""
        m = self.model
        batch, dtype, device = joint_positions.shape[0], joint_positions.dtype, joint_positions.device
        needed = set()
        for b in bodies:  # every body on the path to the root
            while b and b not in needed:
                needed.add(b)
                b = int(m.body_parentid[b])
        world: dict[int, torch.Tensor] = {0: torch.eye(4, dtype=dtype, device=device).expand(batch, 4, 4)}
        for b in sorted(needed):  # MuJoCo numbers parents before their children
            if self._on_loose_joint(b):
                world[b] = self._fixed_world[b].to(dtype=dtype, device=device).expand(batch, 4, 4)
                continue
            pose = world[int(m.body_parentid[b])] @ self._local[b].to(dtype=dtype, device=device)
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                pose = pose @ self._joint_transform(j, joint_positions)
            world[b] = pose
        return torch.stack([world[b] for b in bodies], dim=1)

    def _on_loose_joint(self, body: int) -> bool:
        loose = (int(mujoco.mjtJoint.mjJNT_FREE), int(mujoco.mjtJoint.mjJNT_BALL))
        joints = range(self.model.body_jntadr[body], self.model.body_jntadr[body] + self.model.body_jntnum[body])
        return any(int(self.model.jnt_type[j]) in loose for j in joints)

    def driven_bodies(self) -> list[int]:
        """Bodies that move when an input joint moves: the input joints' bodies and their descendants."""
        driven = {int(self.model.jnt_bodyid[j]) for j in self.joint_ids}
        for b in range(1, self.model.nbody):  # parents come first
            if int(self.model.body_parentid[b]) in driven:
                driven.add(b)
        return sorted(driven)

    def _joint_transform(self, joint: int, joint_positions: torch.Tensor) -> torch.Tensor:
        m = self.model
        dtype, device = joint_positions.dtype, joint_positions.device
        batch = joint_positions.shape[0]
        address = m.jnt_qposadr[joint]
        if joint in self._input_of:
            q = joint_positions[:, self._input_of[joint]]
        else:  # a joint that is not an input stays where the reference data had it
            q = self._rest[address].to(dtype=dtype, device=device).expand(batch)
        q = q - float(m.qpos0[address])
        axis = torch.tensor(m.jnt_axis[joint], dtype=dtype, device=device)
        anchor = torch.tensor(m.jnt_pos[joint], dtype=dtype, device=device)
        transform = torch.eye(4, dtype=dtype, device=device).repeat(batch, 1, 1)
        kind = int(m.jnt_type[joint])
        if kind == int(mujoco.mjtJoint.mjJNT_HINGE):
            rotation = _axis_angle(axis, q)
            transform[:, :3, :3] = rotation
            transform[:, :3, 3] = anchor - rotation @ anchor
        elif kind == int(mujoco.mjtJoint.mjJNT_SLIDE):
            transform[:, :3, 3] = q[:, None] * axis
        else:
            raise ValueError(f"joint {m.joint(joint).name} is not a hinge or slide joint")
        return transform
