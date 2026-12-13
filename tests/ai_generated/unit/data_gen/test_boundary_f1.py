"""Boundary F1 for depth and normals, and the plain errors."""

import numpy as np

from Halo_VLA.metrics.geometry import BoundaryF1, GeometryErrors


def step(position=8, size=16):
    depth = np.ones((size, size))
    depth[:, position:] = 2.0
    return depth


def test_identical_edges_score_one_and_missing_edges_zero():
    valid = np.ones((16, 16), bool)
    assert BoundaryF1.depth(step(), step(), valid) == 1.0
    assert BoundaryF1.depth(np.ones((16, 16)), step(), valid) == 0.0
    assert BoundaryF1.depth(step(9), step(8), valid) == 0.0  # one pixel off is a miss


def test_a_blurred_edge_scores_lower_than_a_sharp_one():
    valid = np.ones((16, 16), bool)
    blurred = step().copy()
    blurred[:, 7], blurred[:, 8] = 1.3, 1.7  # the same jump spread over three pixel pairs
    assert BoundaryF1.depth(blurred, step(), valid) < BoundaryF1.depth(step(), step(), valid)


def test_normal_edges_and_errors():
    flat = np.zeros((8, 8, 3))
    flat[..., 2] = -1
    crease = flat.copy()
    crease[:, 4:] = np.array([0.0, 0.7071, -0.7071])  # a 45 degree fold
    valid = np.ones((8, 8), bool)
    assert BoundaryF1.normal(crease, crease, valid) == 1.0
    assert BoundaryF1.normal(flat, crease, valid) == 0.0
    assert abs(GeometryErrors.normal_deg(crease, flat, valid) - 22.5) < 0.1
    assert (
        GeometryErrors.depth_abs_rel(step() * 3, step(), np.ones((16, 16), bool)) < 1e-9
    )  # scale does not count
