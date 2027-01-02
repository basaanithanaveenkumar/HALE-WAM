import torch

from Navik_VLA.nn.models.consistency import StaticCameraConsistency

SIZE, FOCAL = 64, 64.0


def camera():
    k = torch.tensor([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1.0]])[None]
    return torch.eye(4)[None], k


def points(depth=1.0):
    """A few arm points on a fronto-parallel patch, ``depth`` metres in front of the camera."""
    x = torch.tensor([-0.2, 0.0, 0.2, -0.1, 0.1])
    y = torch.tensor([-0.1, 0.1, 0.0, 0.15, -0.15])
    return torch.stack([x, y, torch.full_like(x, depth)], -1)[None]


def run(predicted, true, depth_map, tolerance=0.0):
    pose, k = camera()
    rule = StaticCameraConsistency(tolerance=tolerance)
    return rule(torch.full((1, 1, SIZE, SIZE), 1.0), predicted, true, depth_map, pose, k)


def test_points_on_the_predicted_depth_cost_nothing():
    wall = torch.full((1, 1, SIZE, SIZE), 1.0)
    loss, info = run(points(), points(), wall)
    assert loss[0] < 1e-6 and info["visible_points"] == 5


def test_a_wrong_predicted_pose_raises_the_loss_and_the_gradient_points_back():
    wall = torch.full((1, 1, SIZE, SIZE), 1.0)
    moved = points(1.0)[:, :, :] + torch.tensor([0.0, 0.0, 0.05])
    moved.requires_grad_(True)
    loss, _ = run(moved, points(), wall)
    assert loss[0] > 0.1  # 5 cm deep, in cm^2 Huber
    loss.sum().backward()
    assert (
        moved.grad[..., 2] > 0
    ).all()  # moving the points back towards the depth lowers the loss


def test_points_hidden_behind_something_are_not_counted():
    wall = torch.full((1, 1, SIZE, SIZE), 1.0)
    wall[..., :, : SIZE // 2] = 0.5  # something 0.5 m away hides the left half of the patch
    _, info = run(points(), points(), wall)
    assert info["visible_points"] < 5


def test_points_that_fell_off_the_arm_outline_are_dropped_by_the_consensus():
    wall = torch.full((1, 1, SIZE, SIZE), 1.0)
    stray = points().clone()
    stray[:, 0, 2] = 1.0  # all on the wall ...
    background = wall.clone()
    background[..., :, :4] = 3.0  # ... but the leftmost point's pixel reads the far floor
    loss_all, _ = run(stray, stray, background)
    assert loss_all[0] < 1e-6  # the stray point is ignored, not averaged in
