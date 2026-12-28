"""The depth-action consistency term over every camera of a run."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from Halo_VLA.data.datasets.droid_dataset.joint_scaler import JointScaler
from Halo_VLA.nn.blocks.kinematics import CameraRig, KinematicTree, TorchKinematics
from Halo_VLA.nn.models.consistency.moving_camera_consistency import MovingCameraConsistency
from Halo_VLA.nn.models.consistency.static_camera_consistency import StaticCameraConsistency


class DepthActionConsistency(nn.Module):
    """Ties the action head and the depth head together: for each predicted future frame of each
    camera, the predicted depth must agree with the motion the predicted actions command.

    Position-controlled arms are commanded slightly past where they should be, to hold against
    gravity: the data's actions include ``gravity torque / stiffness``. Left in, the true actions
    would sit about 4 cm from the realized motion (measured on ALOHA) and the loss would push the
    action head away from them, so the dataset supplies those offsets and they are subtracted.

    Timing: predicted frame ``f`` is ``(f + 1) * frame_stride`` steps ahead; the action that
    commands that moment is chunk step ``(f + 1) * frame_stride - 1``. Frames beyond the chunk
    are skipped.

    Each camera uses the rule that fits its mount (:class:`CameraRig`): ``moving`` cameras the
    depth warp of :class:`MovingCameraConsistency`, ``static`` ones the arm points of
    :class:`StaticCameraConsistency`. Actions are absolute joint targets; forward kinematics turns
    them into camera and link poses, so composing the chunk's steps is not needed.

    Weight: 0 for ``warmup_steps`` training steps, then rising linearly to ``weight`` over
    ``ramp_steps``; each sample is scaled by its flow time (noisier action estimates count less).

    Args:
        tree: the robot's kinematic tree (``meta/kinematics.npz`` of a replayed dataset).
        rigs: the run's cameras, in the order the dataset stacks them.
        frame_stride: steps between predicted frames.
        chunk_size: actions per chunk.
        weight, warmup_steps, ramp_steps: the schedule.
        detach_depth: train only the action head with this term (recommended first).
        tolerance, delta, dynamic_threshold, visibility_tolerance: see the two rules (metres).
        action_scaler: the dataset's per-joint scaling; actions come from the model in scaled units
            and are turned back into radians and metres here (``None``: already in joint units).
    """

    def __init__(
        self,
        tree: KinematicTree,
        rigs: list[CameraRig],
        frame_stride: int,
        chunk_size: int,
        weight: float = 1.0,
        warmup_steps: int = 2000,
        ramp_steps: int = 2000,
        detach_depth: bool = True,
        tolerance: float = 0.015,
        delta: float = 0.01,
        dynamic_threshold: float = 0.03,
        visibility_tolerance: float = 0.02,
        action_scaler: JointScaler | None = None,
        action_mode: str = "absolute",
        action_scale: torch.Tensor | None = None,
        frame_action_steps: tuple[int, ...] | None = None,
        grad_accum_steps: int = 1,
    ) -> None:
        super().__init__()
        if action_mode not in ("absolute", "delta"):
            raise ValueError(f"unknown action_mode {action_mode!r}; expected 'absolute' or 'delta'")
        joints = len(tree.input_names)
        mean = torch.zeros(joints) if action_scaler is None else torch.as_tensor(action_scaler.mean)
        std = torch.ones(joints) if action_scaler is None else torch.as_tensor(action_scaler.std)
        scale = torch.ones(joints) if action_scale is None else torch.as_tensor(action_scale)
        self.action_mode = action_mode
        self.register_buffer("action_mean", mean.float(), persistent=False)
        self.register_buffer("action_std", std.float(), persistent=False)
        self.register_buffer("action_scale", scale.float(), persistent=False)
        self.kinematics, self.rigs = TorchKinematics(tree), rigs
        self.frame_stride, self.chunk_size = frame_stride, chunk_size
        self.frame_action_steps = tuple(frame_action_steps) if frame_action_steps is not None else None
        self.weight, self.warmup_steps, self.ramp_steps, self.detach_depth = (
            weight,
            warmup_steps,
            ramp_steps,
            detach_depth,
        )
        self.moving = MovingCameraConsistency(tolerance, delta, dynamic_threshold)
        self.static = StaticCameraConsistency(
            tolerance, delta, visibility_tolerance, dynamic_threshold
        )
        self.register_buffer("steps", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_micro_steps", torch.zeros((), dtype=torch.long), persistent=False)
        self.grad_accum_steps = max(1, int(grad_accum_steps))

    @classmethod
    def from_dataset(
        cls,
        root: str | Path,
        camera_keys: list[str],
        frame_stride: int,
        chunk_size: int,
        **settings,
    ) -> DepthActionConsistency:
        """Build from a dataset written by ``hale-wam-sim-replay``: its kinematic tree, camera rigs
        and (when it exists) the per-joint scaling the training data uses.

        Args:
            camera_keys: the run's cameras, in the order the dataset stacks them.
        """
        root = Path(root)
        rigs = {
            r["key"]: CameraRig.from_dict(r)
            for r in json.loads((root / "meta" / "cameras.json").read_text())
        }
        missing = [k for k in camera_keys if k not in rigs]
        if missing:
            raise ValueError(f"{root} has no camera {missing}; it has {sorted(rigs)}")
        stats = root / "meta" / "joint_stats.json"
        scaler = JointScaler.load(stats)[0] if stats.is_file() else None
        tree = KinematicTree.load(root / "meta" / "kinematics.npz")
        return cls(
            tree,
            [rigs[k] for k in camera_keys],
            frame_stride,
            chunk_size,
            action_scaler=scaler,
            **settings,
        )

    def action_step(self, frame: int) -> int:
        if self.frame_action_steps is not None:
            return self.frame_action_steps[frame] if 0 <= frame < len(self.frame_action_steps) else self.chunk_size
        return (frame + 1) * self.frame_stride - 1

    def scale(self) -> float:
        """The current weight of the term."""
        done = int(self.steps) - 1 - self.warmup_steps  # ``steps`` already counts the running step
        if done < 0:
            return 0.0
        return self.weight * min(1.0, (done + 1) / max(self.ramp_steps, 1))

    def forward(
        self,
        depth_predicted: torch.Tensor,
        rows: torch.Tensor,
        actions: torch.Tensor,
        flow_time: torch.Tensor,
        states: torch.Tensor,
        depth_now: torch.Tensor,
        depth_true: torch.Tensor,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            depth_predicted: ``[n, 1, H, W]`` metres, one predicted frame per row.
            rows: ``[n, 3]`` long: sample, camera index, frame index of each predicted frame.
            actions: predicted action chunk ``[B, chunk, J]`` in the model's scaled units.
            flow_time: ``[B]`` flow time of each sample's action estimate (1 = clean).
            states: true joint positions ``[B, F + 1, J]``: now, then at each predicted frame.
            depth_now: observed ``D(t)`` ``[B, C, 1, H, W]`` metres per camera.
            depth_true: true future depth ``[B, C, F, 1, H, W]`` metres (visibility, static cameras).
            offsets: ``[B, F, J]``, what the data's commanded targets add to the pose they aim for
                (gravity compensation); subtracted from the action. ``None``: nothing to subtract.

        Returns:
            ``(weighted loss, info)``.
        """
        if self.training:
            self._micro_steps += 1
            if int(self._micro_steps.item()) % self.grad_accum_steps == 0:
                self.steps += 1  # count optimizer steps, not microbatches
        zero = actions.new_zeros(())
        usable = torch.as_tensor(
            [self.action_step(int(f)) < self.chunk_size for f in rows[:, 2]], device=rows.device
        )
        rows, depth_predicted = rows[usable], depth_predicted[usable]
        if self.scale() == 0.0 or len(rows) == 0:
            return zero, {"consistency": 0.0}
        if self.detach_depth:
            depth_predicted = depth_predicted.detach()
        actions = actions * self.action_std + self.action_mean  # back to radians and metres
        if self.action_mode == "delta":
            actions = states[:, :1, :] + torch.cumsum(actions * self.action_scale, dim=1)
        losses, info = [], {}
        dtype = torch.float32
        for c, rig in enumerate(self.rigs):
            pick = rows[:, 1] == c
            if not bool(pick.any()):
                continue
            b, f = rows[pick, 0], rows[pick, 2]
            steps = torch.as_tensor([self.action_step(int(x)) for x in f], device=rows.device)
            q_hat = actions[b, steps].to(dtype)
            if offsets is not None:
                q_hat = q_hat - offsets[b, f].to(dtype)  # the pose the command aims for
            q_true = states[b, f + 1].to(dtype)
            k = torch.as_tensor(rig.intrinsics, dtype=dtype, device=actions.device).expand(
                len(b), 3, 3
            )
            if rig.mount == "moving":
                now = self.kinematics.camera_poses(states[b, 0].to(dtype), rig)
                future = self.kinematics.camera_poses(q_hat, rig)
                per_image, details = self.moving(
                    depth_now[b, c].to(dtype),
                    depth_predicted[pick].to(dtype),
                    k,
                    torch.linalg.inv(now) @ future,
                )
            else:
                pose = self.kinematics.camera_poses(q_hat, rig)
                per_image, details = self.static(
                    depth_predicted[pick].to(dtype),
                    self.kinematics.surface_points(q_hat),
                    self.kinematics.surface_points(q_true),
                    depth_true[b, c, f].to(dtype),
                    pose,
                    k,
                )
            losses.append(per_image * flow_time[b].to(dtype))
            info.update(
                {
                    f"{rig.name}/{key}": float(value.detach().mean()) if torch.is_tensor(value) else value
                    for key, value in details.items()
                }
            )
        if not losses:
            return zero, {"consistency": 0.0, "consistency_weight": self.scale()}
        loss = torch.cat(losses).mean()
        info["consistency"] = float(loss.detach())
        info["consistency_weight"] = self.scale()
        return self.scale() * loss, info
