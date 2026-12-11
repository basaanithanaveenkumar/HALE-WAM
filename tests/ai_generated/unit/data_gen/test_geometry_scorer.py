"""Depth and normal error scores."""

import torch

from Halo_VLA.data_gen.geometry_encoding import encode_depth
from Halo_VLA.visualization.geometrystudy import GeometryScorer


def make(depth_m: float, normal=(0.0, 0.0, 1.0), size=8):
    encoded = torch.from_numpy(encode_depth(torch.full((size, size), depth_m).numpy()))
    label = torch.cat([encoded[None], torch.tensor(normal).view(3, 1, 1).expand(3, size, size)])
    return torch.cat([torch.zeros(3, size, size), label]), label, torch.ones(1, size, size)


def test_perfect_prediction_scores_zero():
    sample, label, valid = make(1.0)
    depth, normal = GeometryScorer.score(sample, label, valid)
    assert depth < 1e-5 and normal < 0.1


def test_known_errors():
    sample, label, valid = make(1.0, normal=(1.0, 0.0, 0.0))
    label[0] = make(2.0)[1][0]  # label depth 2 m, prediction 1 m -> |1 - 2| / 2
    label[1:] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)  # 90 degrees from the prediction
    depth, normal = GeometryScorer.score(sample, label, valid)
    assert abs(depth - 0.5) < 1e-3 and abs(normal - 90.0) < 0.1


def test_nothing_valid_gives_nan():
    sample, label, valid = make(1.0)
    depth, normal = GeometryScorer.score(sample, label, valid * 0)
    assert depth != depth and normal != normal
