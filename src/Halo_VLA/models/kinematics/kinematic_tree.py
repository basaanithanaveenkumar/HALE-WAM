"""A robot's kinematic tree as plain arrays: saved by the replay, read without MuJoCo."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: joint kinds, as in MuJoCo
FREE, BALL, SLIDE, HINGE = 0, 1, 2, 3
#: geom groups the default renderer draws, so their points appear in depth images
VISIBLE_GROUPS = (0, 1, 2)


@dataclass(frozen=True)
class KinematicTree:
    """Everything forward kinematics needs, for bodies ``0 .. n-1`` (0 is the world).

    Args:
        body_names, body_parent: names and parent index of every body (parents come first).
        body_local: ``[n, 4, 4]`` pose of each body in its parent before its joints.
        body_reference: ``[n, 4, 4]`` world pose in the reference state, used for bodies on a free
            or ball joint (a loose object, or a floating base held in place).
        joint_body, joint_type, joint_axis, joint_anchor, joint_zero: per joint: its body, kind,
            axis and anchor in the body frame, and the position that means "no motion".
        joint_input: index of the joint in the input vector, ``-1`` if it is not an input.
        joint_rest: position of non-input joints.
        input_names: the input joints, in input order (the action order).
        point_body, point_local: sample points on the robot's visible surface, in their body frame.
    """

    body_names: list[str]
    body_parent: np.ndarray
    body_local: np.ndarray
    body_reference: np.ndarray
    joint_body: np.ndarray
    joint_type: np.ndarray
    joint_axis: np.ndarray
    joint_anchor: np.ndarray
    joint_zero: np.ndarray
    joint_input: np.ndarray
    joint_rest: np.ndarray
    input_names: list[str]
    point_body: np.ndarray
    point_local: np.ndarray

    @classmethod
    def from_mujoco(
        cls, model, data, inputs: list[str], points_per_body: int = 64, seed: int = 0
    ) -> KinematicTree:
        """Read the tree of ``model`` in the pose of ``data``; ``inputs`` are joint names."""
        import mujoco

        mujoco.mj_kinematics(model, data)

        def pose(position, rotation):
            out = np.eye(4)
            out[:3, :3], out[:3, 3] = np.asarray(rotation).reshape(3, 3), position
            return out

        def quat_matrix(quat):
            out = np.zeros(9)
            mujoco.mju_quat2Mat(out, quat)
            return out

        local = np.stack(
            [pose(model.body_pos[b], quat_matrix(model.body_quat[b])) for b in range(model.nbody)]
        )
        reference = np.stack([pose(data.xpos[b], data.xmat[b]) for b in range(model.nbody)])
        input_of = {model.joint(name).id: i for i, name in enumerate(inputs)}
        joints = range(model.njnt)
        tree_inputs = np.array([input_of.get(j, -1) for j in joints])
        points_body, points_local = cls._surface_points(
            model, tree_inputs, points_per_body, np.random.default_rng(seed)
        )
        return cls(
            body_names=[model.body(b).name for b in range(model.nbody)],
            body_parent=np.asarray(model.body_parentid, np.int64),
            body_local=local,
            body_reference=reference,
            joint_body=np.asarray(model.jnt_bodyid, np.int64),
            joint_type=np.asarray(model.jnt_type, np.int64),
            joint_axis=np.asarray(model.jnt_axis, np.float64),
            joint_anchor=np.asarray(model.jnt_pos, np.float64),
            joint_zero=np.array([model.qpos0[model.jnt_qposadr[j]] for j in joints]),
            joint_input=tree_inputs,
            joint_rest=np.array([data.qpos[model.jnt_qposadr[j]] for j in joints]),
            input_names=list(inputs),
            point_body=points_body,
            point_local=points_local,
        )

    @staticmethod
    def _surface_points(model, joint_input, per_body, rng) -> tuple[np.ndarray, np.ndarray]:
        """Mesh vertices of the visible geoms of bodies the inputs move, ``per_body`` each."""
        import mujoco

        driven = {int(model.jnt_bodyid[j]) for j in range(model.njnt) if joint_input[j] >= 0}
        for b in range(1, model.nbody):
            if int(model.body_parentid[b]) in driven:
                driven.add(b)
        bodies, points = [], []
        for b in sorted(driven):
            vertices = []
            for g in range(model.ngeom):
                if int(model.geom_bodyid[g]) != b or int(model.geom_group[g]) not in VISIBLE_GROUPS:
                    continue
                if int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                    continue
                mesh = int(model.geom_dataid[g])
                start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, model.geom_quat[g])
                vertices.append(
                    model.mesh_vert[start : start + count] @ rotation.reshape(3, 3).T
                    + model.geom_pos[g]
                )
            if not vertices:
                continue
            vertices = np.concatenate(vertices)
            pick = rng.choice(len(vertices), size=min(per_body, len(vertices)), replace=False)
            bodies.append(np.full(len(pick), b))
            points.append(vertices[pick])
        if not points:
            return np.zeros(0, np.int64), np.zeros((0, 3))
        return np.concatenate(bodies).astype(np.int64), np.concatenate(points)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        arrays = {k: v for k, v in self.__dict__.items() if isinstance(v, np.ndarray)}
        np.savez_compressed(path, **arrays)
        path.with_suffix(".json").write_text(
            json.dumps({"body_names": self.body_names, "input_names": self.input_names})
        )

    @classmethod
    def load(cls, path: str | Path) -> KinematicTree:
        path = Path(path)
        arrays = dict(np.load(path))
        names = json.loads(path.with_suffix(".json").read_text())
        return cls(**names, **arrays)
