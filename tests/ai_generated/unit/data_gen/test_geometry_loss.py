"""GeometryLoss: zero on a perfect prediction, masked by validity, and the consistency term sees a plane."""

import torch

from Halo_VLA.data_gen import encode_depth
from Halo_VLA.models.visual_prediction.geometry_loss import GeometryLoss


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
