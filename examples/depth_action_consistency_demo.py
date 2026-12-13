"""Depth-action consistency on a made-up scene: the four things worth seeing, in one minute.

    python examples/depth_action_consistency_demo.py

A camera looks at a tilted wall. It moves, so the wall's depth map changes. The consistency term
asks: does the motion the *action head* claims explain the change between the depth map now and
the depth the *world model* predicts for later?

1. the true motion costs nothing, half of it costs a lot;
2. on a flat wall seen head-on a sideways move changes no depth: the term cannot see it (a blind spot);
3. the gradient pushes the action towards the true motion;
4. a box that moves by itself would fool the warp; the consensus mask drops it.
"""

from __future__ import annotations

import math

import torch

from Halo_VLA.models.consistency import MovingCameraConsistency

H, W, FOCAL = 96, 128, 100.0


def rotation(rotvec) -> torch.Tensor:
    """Rodrigues: axis-angle vector -> 3 x 3 rotation matrix."""
    rv = torch.tensor(rotvec, dtype=torch.float64)
    theta = float(rv.norm())
    if theta < 1e-12:
        return torch.eye(3, dtype=torch.float64)
    k = rv / theta
    cross = torch.tensor(
        [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=torch.float64
    )
    return (
        torch.eye(3, dtype=torch.float64)
        + math.sin(theta) * cross
        + (1 - math.cos(theta)) * cross @ cross
    )


def pose(translation, rotvec=(0.0, 0.0, 0.0)) -> torch.Tensor:
    out = torch.eye(4, dtype=torch.float64)
    out[:3, :3], out[:3, 3] = rotation(rotvec), torch.tensor(translation, dtype=torch.float64)
    return out[None]


def scene(motion, tilt=0.2):
    """The plane ``z = 0.5 + tilt * x`` seen now, and after the camera moved by ``motion``.

    Returns ``(depth now, depth later, intrinsics)``; depth maps are ``[1, 1, H, W]`` in metres."""
    k = torch.tensor([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]], dtype=torch.float64)[None]
    v, u = torch.meshgrid(
        torch.arange(H, dtype=torch.float64) + 0.5,
        torch.arange(W, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    rx, ry = (u - W / 2) / FOCAL, (v - H / 2) / FOCAL
    now = 0.5 / (1.0 - tilt * rx)
    translation, rotvec = motion
    rays = torch.einsum("ij,jhw->ihw", rotation(rotvec), torch.stack([rx, ry, torch.ones_like(rx)]))
    t = torch.tensor(translation, dtype=torch.float64)
    later = (0.5 + tilt * t[0] - t[2]) / (rays[2] - tilt * rays[0])
    return now[None, None], later[None, None], k


def loss(motion, claimed, tilt=0.2, tolerance=0.0) -> float:
    now, later, k = scene(motion, tilt)
    per_image, _ = MovingCameraConsistency(tolerance=tolerance)(now, later, k, pose(*claimed))
    return float(per_image[0])


def main() -> None:
    print("1. the action head's claim against the true motion (loss in cm^2, Huber)")
    for name, motion in (
        ("forward 5 cm", ((0, 0, 0.05), (0, 0, 0))),
        ("left 5 cm", ((-0.05, 0, 0), (0, 0, 0))),
        ("yaw 5 deg + 3 cm", ((0, 0, 0.03), (0, 0.0873, 0))),
    ):
        half = (tuple(x / 2 for x in motion[0]), motion[1])
        print(
            f"   {name:18s} claims the truth: {loss(motion, motion):9.5f}   claims half: {loss(motion, half):9.5f}"
        )

    print("2. a flat wall seen head-on cannot show a sideways move")
    left = ((-0.05, 0, 0), (0, 0, 0))
    print(
        f"   tilted wall: truth {loss(left, left):.5f}, 'did not move' {loss(left, ((0, 0, 0), (0, 0, 0))):.5f}"
    )
    print(
        f"   flat wall:   truth {loss(left, left, tilt=0.0):.5f}, 'did not move' {loss(left, ((0, 0, 0), (0, 0, 0)), tilt=0.0):.5f}  <- both zero"
    )

    print("3. the gradient points at the true forward move (5 cm)")
    now, later, k = scene(((0, 0, 0.05), (0, 0, 0)))
    dz = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    transform = torch.eye(4, dtype=torch.float64) + torch.zeros(
        4, 4, dtype=torch.float64
    ).index_put((torch.tensor([2]), torch.tensor([3])), dz.reshape(1))
    per_image, _ = MovingCameraConsistency(tolerance=0.0)(now, later, k, transform[None])
    per_image.sum().backward()
    print(
        f"   claimed 2 cm; d loss / d dz = {float(dz.grad):.4f} (negative: moving dz up, towards 5 cm, lowers the loss)"
    )

    print("4. a box that moves by itself")
    now, later, k = scene(((0, 0, 0.05), (0, 0, 0)))
    later = later.clone()
    later[..., 30:60, 40:80] -= 0.10  # a box slides 10 cm towards the camera between the two frames
    truth = pose((0, 0, 0.05))
    for mask, threshold in (("mask off", 10.0), ("mask on (3 cm)", 0.03)):
        per_image, info = MovingCameraConsistency(tolerance=0.0, dynamic_threshold=threshold)(
            now, later, k, truth
        )
        print(
            f"   {mask:15s} loss for the TRUE action: {float(per_image[0]):9.5f}  (pixels kept: {info['valid_fraction']:.0%})"
        )


if __name__ == "__main__":
    main()
