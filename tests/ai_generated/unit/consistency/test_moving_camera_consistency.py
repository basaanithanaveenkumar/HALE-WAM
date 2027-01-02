"""The wrist-camera depth warp on synthetic scenes, after the reference module's self-test."""

import math

import pytest
import torch

from Navik_VLA.nn.models.consistency import MovingCameraConsistency


def rotation(rotvec):
    rv = torch.tensor(rotvec, dtype=torch.float64)
    theta = rv.norm()
    if theta < 1e-12:
        return torch.eye(3, dtype=torch.float64)
    k = rv / theta
    kx = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=torch.float64)
    return (
        torch.eye(3, dtype=torch.float64) + math.sin(theta) * kx + (1 - math.cos(theta)) * kx @ kx
    )


def pose(translation, rotvec):
    out = torch.eye(4, dtype=torch.float64)
    out[:3, :3], out[:3, 3] = rotation(rotvec), torch.tensor(translation, dtype=torch.float64)
    return out


def scene(motion, tilt=0.2, size=(96, 128), focal=100.0):
    """A plane z = 0.5 + tilt * x seen now and after the camera moved by ``motion``.

    Returns current depth, future depth, intrinsics (pixel centres at i + 0.5, cx = W / 2)."""
    h, w = size
    k = torch.tensor([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]], dtype=torch.float64)
    v, u = torch.meshgrid(
        torch.arange(h, dtype=torch.float64) + 0.5,
        torch.arange(w, dtype=torch.float64) + 0.5,
        indexing="ij",
    )
    rx, ry = (u - w / 2) / focal, (v - h / 2) / focal
    depth_now = 0.5 / (1.0 - tilt * rx)
    t, rv = motion
    rays = torch.einsum("ij,jhw->ihw", rotation(rv), torch.stack([rx, ry, torch.ones_like(rx)]))
    t = torch.tensor(t, dtype=torch.float64)
    depth_future = (0.5 + tilt * t[0] - t[2]) / (rays[2] - tilt * rays[0])
    return depth_now[None, None], depth_future[None, None], k[None]


def loss(motion, action, tilt=0.2, tolerance=0.0):
    now, future, k = scene(motion, tilt)
    per_image, info = MovingCameraConsistency(tolerance=tolerance)(
        now, future, k, pose(*action)[None]
    )
    return float(per_image[0]), info


@pytest.mark.parametrize(
    "motion",
    [
        ((0.0, 0.0, 0.05), (0.0, 0.0, 0.0)),
        ((-0.05, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.03), (0.0, 0.0873, 0.0)),
    ],
    ids=["forward 5 cm", "left 5 cm", "yaw 5 deg + 3 cm"],
)
def test_the_true_motion_costs_nothing_and_half_of_it_costs_more(motion):
    good, info = loss(motion, motion)
    half = (tuple(x * 0.5 for x in motion[0]), motion[1])
    bad, _ = loss(motion, half)
    assert good < 1e-6 and info["valid_fraction"] > 0.5
    assert bad > 100 * max(good, 1e-9)


def test_a_flat_wall_cannot_see_a_sideways_move():
    motion = ((-0.05, 0.0, 0.0), (0.0, 0.0, 0.0))
    true_action, _ = loss(motion, motion, tilt=0.0)
    no_motion, _ = loss(motion, ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), tilt=0.0)
    assert true_action < 1e-6 and no_motion < 1e-6  # both zero: the blind spot


def test_the_gradient_pushes_the_action_towards_the_true_motion():
    now, future, k = scene(((0.0, 0.0, 0.05), (0.0, 0.0, 0.0)))
    dz = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
    transform = torch.eye(4, dtype=torch.float64).clone()
    transform = transform + torch.zeros(4, 4, dtype=torch.float64).index_put(
        (torch.tensor([2]), torch.tensor([3])), dz.reshape(1)
    )
    per_image, _ = MovingCameraConsistency(tolerance=0.0)(now, future, k, transform[None])
    per_image.sum().backward()
    assert dz.grad < 0  # increasing dz (towards the true 0.05) lowers the loss


def test_a_small_disagreement_inside_the_tolerance_is_free():
    motion = ((0.0, 0.0, 0.05), (0.0, 0.0, 0.0))
    near = ((0.0, 0.0, 0.045), (0.0, 0.0, 0.0))
    assert loss(motion, near, tolerance=0.015)[0] < 1e-9 < loss(motion, near, tolerance=0.0)[0]
