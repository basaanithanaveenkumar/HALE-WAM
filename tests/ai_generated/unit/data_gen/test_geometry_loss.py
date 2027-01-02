"""GeometryLoss: zero on a perfect prediction, masked by validity, and the consistency term sees a plane."""

import torch

from Navik_VLA.data.generation import encode_depth
from Navik_VLA.losses.objectives.geometry_loss import GeometryLoss


def plane(batch=2, size=24):
    depth = torch.from_numpy(encode_depth(torch.full((batch, 1, size, size), 1.5).numpy()))
    normal = torch.zeros(batch, 3, size, size)
    normal[:, 2] = -1.0
    return torch.cat([depth, normal], dim=1), torch.ones(batch, 1, size, size)


def test_perfect_prediction_has_no_depth_or_normal_error():
    target, valid = plane()
    out = GeometryLoss()(target.clone(), target, valid)
    assert out["loss_depth"] < 1e-6 and out["loss_depth_grad"] < 1e-6 and out["loss_normal"] < 1e-6


def test_errors_are_ignored_where_the_teacher_is_not_trusted():
    target, valid = plane()
    pred = target.clone()
    pred[:, 0, :4, :4] += 5.0
    valid[:, :, :4, :4] = 0.0
    assert GeometryLoss()(pred, target, valid)["loss_depth"] < 1e-6


def test_consistency_is_low_for_a_fronto_parallel_plane_and_high_for_wrong_normals():
    target, valid = plane()
    loss = GeometryLoss(consistency_weight=1.0)
    good = loss(target.clone(), target, valid)["loss_consistency"]
    wrong = target.clone()
    wrong[:, 1:] = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)  # normals along x
    bad = loss(wrong, target, valid)["loss_consistency"]
    assert good < 0.05 < bad


def test_depth_only_and_normal_only_models():
    target, valid = plane()
    depth_only = GeometryLoss(has_normal=False)(target[:, :1] + 0.1, target[:, :1], valid)
    assert (
        depth_only["loss_depth"] > 0
        and depth_only["loss_normal"] == 0
        and depth_only["loss_consistency"] == 0
    )
    normal_only = GeometryLoss(has_depth=False)(target[:, 1:], target[:, 1:], valid)
    assert normal_only["loss_normal"] < 1e-6 and normal_only["loss_depth"] == 0


def test_multiscale_terms_punish_a_blurred_edge():
    size = 32
    sharp = torch.zeros(1, 1, size, size)
    sharp[..., size // 2 :] = 1.0  # a depth step
    blurred = torch.nn.functional.avg_pool2d(
        torch.nn.functional.pad(sharp, (3, 3, 3, 3), mode="replicate"), 7, 1
    )
    normal = torch.zeros(1, 3, size, size)
    normal[:, 2] = -1.0
    valid = torch.ones(1, 1, size, size)
    loss = GeometryLoss(consistency_weight=0.0)
    exact = loss(torch.cat([sharp, normal], 1), torch.cat([sharp, normal], 1), valid)
    blur = loss(torch.cat([blurred, normal], 1), torch.cat([sharp, normal], 1), valid)
    assert exact["loss_depth_multiscale"] < 1e-6 < blur["loss_depth_multiscale"]
