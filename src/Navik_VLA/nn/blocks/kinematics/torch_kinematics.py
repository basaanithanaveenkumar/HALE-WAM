"""Differentiable forward kinematics of a kinematic tree, in torch."""

from __future__ import annotations

import torch

from Navik_VLA.nn.blocks.kinematics.kinematic_tree import BALL, FREE, HINGE, SLIDE, KinematicTree


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrices ``[B, 3, 3]`` about a fixed unit ``axis [3]`` by ``angle [B]`` (Rodrigues)."""
    k = torch.zeros(3, 3, dtype=angle.dtype, device=angle.device)
    k[0, 1], k[0, 2], k[1, 0], k[1, 2], k[2, 0], k[2, 1] = (
        -axis[2],
        axis[1],
        axis[2],
        -axis[0],
        -axis[1],
        axis[0],
    )
    s, c = torch.sin(angle)[:, None, None], torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device)
    return eye + s * k + (1 - c) * (k @ k)


class TorchKinematics:
    """World poses of robot links for given joint positions, with gradients.

    A body sits at ``parent * local``, then each of its joints acts: a hinge rotates about its
    axis through its anchor by ``q - zero``, a slide moves along its axis by ``q - zero``. A body
    on a free or ball joint keeps its reference pose, and the bodies below it follow their own
    joints from there. This is MuJoCo's rule; the tests check it against MuJoCo.

    Args:
        tree: the robot's :class:`KinematicTree`.
    """

    def __init__(self, tree: KinematicTree) -> None:
        self.tree = tree
        self.loose = {
            int(tree.joint_body[j])
            for j in range(len(tree.joint_type))
            if int(tree.joint_type[j]) in (FREE, BALL)
        }
        self._joints_of: dict[int, list[int]] = {}
        for j, b in enumerate(tree.joint_body):
            self._joints_of.setdefault(int(b), []).append(j)
        self._cache: dict = {}

    @classmethod
    def from_mujoco(cls, model, inputs: list[str], data=None) -> TorchKinematics:
        import mujoco

        return cls(
            KinematicTree.from_mujoco(
                model, data if data is not None else mujoco.MjData(model), inputs
            )
        )

    def driven_bodies(self) -> list[int]:
        """Bodies that move with the inputs: the input joints' bodies and their descendants."""
        tree = self.tree
        driven = {
            int(tree.joint_body[j])
            for j in range(len(tree.joint_input))
            if tree.joint_input[j] >= 0
        }
        for b in range(1, len(tree.body_parent)):
            if int(tree.body_parent[b]) in driven:
                driven.add(b)
        return sorted(driven)

    def _tensor(self, name: str, dtype, device) -> torch.Tensor:
        key = (name, dtype, device)
        if key not in self._cache:
            self._cache[key] = torch.as_tensor(getattr(self.tree, name), dtype=dtype, device=device)
        return self._cache[key]

    def body_poses(self, joint_positions: torch.Tensor, bodies: list[int]) -> torch.Tensor:
        """World poses ``[B, len(bodies), 4, 4]`` for ``joint_positions [B, J]``."""
        tree = self.tree
        batch, dtype, device = (
            joint_positions.shape[0],
            joint_positions.dtype,
            joint_positions.device,
        )
        local, reference = self._tensor("body_local", dtype, device), self._tensor(
            "body_reference", dtype, device
        )
        needed = set()
        for b in bodies:  # every body on the path to the root
            while b and b not in needed:
                needed.add(b)
                b = int(tree.body_parent[b])
        world = {0: torch.eye(4, dtype=dtype, device=device).expand(batch, 4, 4)}
        for b in sorted(needed):  # parents are numbered before their children
            if b in self.loose:
                world[b] = reference[b].expand(batch, 4, 4)
                continue
            pose = world[int(tree.body_parent[b])] @ local[b]
            for j in self._joints_of.get(b, []):
                pose = pose @ self._joint_transform(j, joint_positions)
            world[b] = pose
        return torch.stack([world[b] for b in bodies], dim=1)

    def _joint_transform(self, j: int, joint_positions: torch.Tensor) -> torch.Tensor:
        tree = self.tree
        dtype, device, batch = (
            joint_positions.dtype,
            joint_positions.device,
            joint_positions.shape[0],
        )
        index = int(tree.joint_input[j])
        q = (
            joint_positions[:, index]
            if index >= 0
            else torch.full((batch,), float(tree.joint_rest[j]), dtype=dtype, device=device)
        )
        q = q - float(tree.joint_zero[j])
        axis = self._tensor("joint_axis", dtype, device)[j]
        anchor = self._tensor("joint_anchor", dtype, device)[j]
        transform = torch.eye(4, dtype=dtype, device=device).repeat(batch, 1, 1)
        kind = int(tree.joint_type[j])
        if kind == HINGE:
            rotation = _axis_angle(axis, q)
            transform[:, :3, :3] = rotation
            transform[:, :3, 3] = anchor - rotation @ anchor
        elif kind == SLIDE:
            transform[:, :3, 3] = q[:, None] * axis
        else:
            raise ValueError(
                f"joint {j} of body {tree.body_names[int(tree.joint_body[j])]} is not a hinge or slide"
            )
        return transform

    def camera_poses(self, joint_positions: torch.Tensor, rig) -> torch.Tensor:
        """World poses ``[B, 4, 4]`` (OpenCV axes) of the camera described by ``rig``."""
        dtype, device = joint_positions.dtype, joint_positions.device
        body_from_camera = torch.as_tensor(rig.body_from_camera, dtype=dtype, device=device)
        if rig.mount == "static":
            return body_from_camera.expand(joint_positions.shape[0], 4, 4)
        body = self.body_poses(joint_positions, [self.tree.body_names.index(rig.body)])[:, 0]
        return body @ body_from_camera

    def surface_points(self, joint_positions: torch.Tensor) -> torch.Tensor:
        """World positions ``[B, P, 3]`` of the robot's surface sample points."""
        tree = self.tree
        dtype, device = joint_positions.dtype, joint_positions.device
        bodies = sorted(set(int(b) for b in tree.point_body))
        poses = self.body_poses(joint_positions, bodies)  # [B, nb, 4, 4]
        slot = torch.as_tensor([bodies.index(int(b)) for b in tree.point_body], device=device)
        local = self._tensor("point_local", dtype, device)  # [P, 3]
        chosen = poses[:, slot]  # [B, P, 4, 4]
        return (chosen[..., :3, :3] @ local[None, :, :, None])[..., 0] + chosen[..., :3, 3]
