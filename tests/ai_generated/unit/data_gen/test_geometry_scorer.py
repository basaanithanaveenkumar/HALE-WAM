"""Depth and normal error scores."""

import torch

from Navik_VLA.data.generation.geometry_encoding import encode_depth
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Navik_VLA.visualization.geometrystudy import GeometryScorer

SEVEN = WorldModelTargets(["rgb", "depth", "normal"])


def make(depth_m: float, normal=(0.0, 0.0, 1.0), size=8):
    encoded = torch.from_numpy(encode_depth(torch.full((size, size), depth_m).numpy()))
    label = torch.cat([encoded[None], torch.tensor(normal).view(3, 1, 1).expand(3, size, size)])
    return torch.cat([torch.zeros(3, size, size), label]), label, torch.ones(1, size, size)


def test_perfect_prediction_scores_zero():
    sample, label, valid = make(1.0)
    depth, normal = GeometryScorer.score(sample, label, valid, SEVEN)
    assert depth < 1e-5 and normal < 0.1


def test_known_errors():
    sample, label, valid = make(1.0, normal=(1.0, 0.0, 0.0))
    label[0] = make(2.0)[1][0]  # label depth 2 m, prediction 1 m -> |1 - 2| / 2
    label[1:] = torch.tensor([0.0, 0.0, 1.0]).view(3, 1, 1)  # 90 degrees from the prediction
    depth, normal = GeometryScorer.score(sample, label, valid, SEVEN)
    assert abs(depth - 0.5) < 1e-3 and abs(normal - 90.0) < 0.1


def test_nothing_valid_gives_nan():
    sample, label, valid = make(1.0)
    depth, normal = GeometryScorer.score(sample, label, valid * 0, SEVEN)
    assert depth != depth and normal != normal


def test_a_depth_and_normal_model_is_scored_on_its_own_layout():
    sample, label, valid = make(1.0)
    depth, normal = GeometryScorer.score(
        sample[3:], label, valid, WorldModelTargets(["depth", "normal"])
    )
    assert depth < 1e-5 and normal < 0.1
    only_depth, missing = GeometryScorer.score(
        sample[3:4], label, valid, WorldModelTargets(["depth"])
    )
    assert only_depth < 1e-5 and missing != missing
