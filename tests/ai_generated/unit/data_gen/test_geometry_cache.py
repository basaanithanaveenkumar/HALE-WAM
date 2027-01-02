"""GeometryCache with a fake teacher: labels are generated once, aligned, and reused."""

import numpy as np
import pytest
import torch

from Navik_VLA.data.generation import GEOMETRY_TEACHERS, GeometryCache, decode_depth, encode_depth
from Navik_VLA.data.generation.teachers import GeometryLabels, GeometryTeacher

CALLS = []


def write_video(path, count=5, size=64):
    """A tiny H.264 clip of ``count`` random frames."""
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=15)
        stream.width = stream.height = size
        stream.pix_fmt = "yuv420p"
        for _ in range(count):
            pixels = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@GEOMETRY_TEACHERS.register_module(name="fake_plane", force=True)
class FakePlaneTeacher(GeometryTeacher):
    """Constant 2 m depth, normals facing the camera, one invalid corner pixel."""

    def infer(self, frames):
        CALLS.append(len(frames))
        n, h, w, _ = frames.shape
        depth = np.full((n, h, w), 2.0, np.float32)
        normal = np.zeros((n, h, w, 3), np.float32)
        normal[..., 2] = -1.0
        valid = np.ones((n, h, w), bool)
        valid[:, 0, 0] = False
        return GeometryLabels(depth, normal, valid, np.full(n, 0.6 * w, np.float32))


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "videos" / "chunk-000" / "cam" / "episode_000000.mp4"
    path.parent.mkdir(parents=True)
    write_video(path, count=5, size=64)
    return path


def test_depth_encoding_round_trips():
    metres = np.array([0.3, 1.0, 4.0, 20.0], np.float32)
    back = decode_depth(torch.from_numpy(encode_depth(metres)))
    assert torch.allclose(back, torch.from_numpy(metres), rtol=1e-4)


def test_labels_are_generated_once_and_aligned(tmp_path, video):
    CALLS.clear()
    cache = GeometryCache(tmp_path / "geo", img_size=32, teacher="fake_plane")
    assert not cache.is_complete(video)
    geometry, valid = cache.get(video, [0, 2, 99])  # 99 repeats the last frame
    assert geometry.shape == (3, 4, 32, 32) and valid.shape == (3, 1, 32, 32)
    assert torch.allclose(
        decode_depth(geometry[:, :1, 1:, 1:]), torch.full((3, 1, 31, 31), 2.0), rtol=1e-2
    )
    assert torch.allclose(geometry[:, 3, 1:, 1:], torch.full((3, 31, 31), -1.0), atol=1e-2)
    assert valid[0, 0, 0, 0] == 0 and valid[0, 0, 1, 1] == 1
    # A second cache object (a new run) finds the files and never calls the teacher again.
    again = GeometryCache(tmp_path / "geo", img_size=32, teacher="fake_plane")
    assert again.is_complete(video)
    again.get(video, [1])
    assert CALLS == [5]


def test_unknown_teacher_is_reported(tmp_path):
    with pytest.raises(ValueError, match="unknown geometry teacher"):
        GeometryCache(tmp_path / "geo", img_size=32, teacher="nope")


def test_tiled_labels_are_kept_apart_from_plain_ones(tmp_path, video):
    plain = GeometryCache(tmp_path / "geo", img_size=32, teacher="fake_plane")
    tiled = GeometryCache(tmp_path / "geo", img_size=32, teacher="fake_plane", tile_scale=2)
    assert plain.teacher_name == "fake_plane" and tiled.teacher_name == "fake_plane_tiled2"
    assert plain._paths(video)[0] != tiled._paths(video)[0]
