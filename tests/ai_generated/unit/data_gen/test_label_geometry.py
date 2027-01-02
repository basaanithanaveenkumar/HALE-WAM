"""Normals from depth, edge-preserving downsampling and the tiled teacher, on known shapes."""

import numpy as np

from Navik_VLA.data.generation.geometry import DepthNormalEstimator, EdgePreservingDownsampler
from Navik_VLA.data.generation.teachers import GeometryLabels, GeometryTeacher, TiledGeometryTeacher

FOCAL = 40.0


def plane_depth(size=32, tilt=0.3, offset=2.0):
    """Depth of the plane z = offset + tilt * y seen by a pinhole camera."""
    v = (np.arange(size) + 0.5 - size / 2) / FOCAL
    ray_y = np.repeat(v[:, None], size, 1)
    return (offset / (1 - tilt * ray_y))[None]


def test_normals_of_a_tilted_plane_are_exact():
    normal = DepthNormalEstimator().estimate(plane_depth(), np.array([FOCAL]))[0]
    expected = np.array([0.0, 0.3, -1.0]) / np.linalg.norm([0.0, 0.3, -1.0])
    assert np.allclose(normal[2:-2, 2:-2], expected, atol=1e-3)


def test_normals_next_to_a_depth_step_come_from_their_own_surface():
    depth = np.full((1, 16, 16), 1.0)
    depth[:, :, 8:] = 3.0  # a box edge: two parallel planes at different depths
    normal = DepthNormalEstimator().estimate(depth, np.array([FOCAL]))[0]
    assert np.allclose(normal[:, 7], [0, 0, -1], atol=1e-6) and np.allclose(
        normal[:, 8], [0, 0, -1], atol=1e-6
    )


def test_downsampling_never_invents_a_depth_between_two_surfaces():
    depth = np.ones((1, 4, 4))
    depth[:, :, 1:] = 5.0  # the first 2x2 block straddles the edge
    normal = np.zeros((1, 4, 4, 3))
    normal[..., 2] = -1
    small, small_normal, small_valid = EdgePreservingDownsampler(2).downsample(
        depth, normal, np.ones((1, 4, 4), bool)
    )
    assert small.shape == (1, 2, 2) and set(np.unique(small)) <= {1.0, 5.0}
    assert small_valid.all() and small_normal.shape == (1, 2, 2, 3)


class ScaledPlaneTeacher(GeometryTeacher):
    """The true plane, but each call returns it times an arbitrary scale, as a tile would."""

    def __init__(self):
        self.calls = 0

    def infer(self, frames):
        self.calls += 1
        n, size = len(frames), frames.shape[1]
        depth = np.repeat(np.full((1, size, size), 2.0), n, 0) * (1.0 + 0.5 * (self.calls > 1))
        normal = np.zeros((n, size, size, 3), np.float32)
        normal[..., 2] = -1
        return GeometryLabels(
            depth.astype(np.float32),
            normal,
            np.ones((n, size, size), bool),
            np.full(n, FOCAL, np.float32),
        )


def test_tiles_are_aligned_to_the_whole_frame_scale():
    base = ScaledPlaneTeacher()
    labels = TiledGeometryTeacher(base, scale=2, overlap=0.25).infer(
        np.zeros((1, 16, 16, 3), np.uint8)
    )
    assert base.calls == 2  # the whole frame, then every tile in one batch
    assert np.allclose(labels.depth, 2.0, rtol=1e-4)  # the tiles' 1.5x scale was removed
    assert labels.depth.shape == (1, 16, 16) and np.allclose(labels.normal[..., 2], -1, atol=1e-4)
