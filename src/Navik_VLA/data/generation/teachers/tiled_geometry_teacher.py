"""Depth-Pro-style multi-scale labelling: a whole-frame pass for layout, zoomed tiles for edges."""

from __future__ import annotations

import numpy as np
from PIL import Image

from Navik_VLA.data.generation.geometry.depth_normal_estimator import DepthNormalEstimator
from Navik_VLA.data.generation.geometry.edge_preserving_downsampler import EdgePreservingDownsampler
from Navik_VLA.data.generation.teachers.geometry_labels import GeometryLabels
from Navik_VLA.data.generation.teachers.geometry_teacher import GeometryTeacher


class TiledGeometryTeacher(GeometryTeacher):
    """Wraps any teacher. Depth Pro (Bochkovskii et al., 2024) sees an image at several scales:
    the whole image for global layout, and overlapping patches at a higher resolution for fine
    detail. This applies the same idea at inference time, around an unmodified teacher:

    1. the base teacher labels the whole frame (layout and scale);
    2. the frame is enlarged ``scale x`` and cut into overlapping frame-sized tiles, so the
       teacher sees every region ``scale x`` closer;
    3. each tile's log-depth is aligned to the whole-frame result by least squares
       (``a * log d + b``), since a tile alone cannot know the scene's scale;
    4. the tiles are blended with weights that fade towards tile borders;
    5. normals are recomputed from the fused depth with the whole-frame focal length (a tile's
       own focal estimate is wrong: it sees a zoomed crop), and everything is brought back to
       the frame size with :class:`EdgePreservingDownsampler`.

    Cost: ``1 + tiles`` teacher passes per frame (10 with the defaults).

    Args:
        base: the teacher to run.
        scale: zoom of the tile pass.
        overlap: share of a tile shared with its neighbour.
    """

    def __init__(self, base: GeometryTeacher, scale: int = 2, overlap: float = 0.25) -> None:
        if scale < 2 or not 0 <= overlap < 1:
            raise ValueError("scale must be >= 2 and overlap in [0, 1)")
        self.base, self.scale, self.overlap = base, scale, overlap
        self._normals = DepthNormalEstimator()

    def infer(self, frames: np.ndarray) -> GeometryLabels:
        n, size, width, _ = frames.shape
        if size != width:
            raise ValueError(f"frames must be square, got {size}x{width}")
        big = self.scale * size
        whole = self.base.infer(frames)
        # 1. Tiles of the enlarged frames, all labelled in one go.
        starts = self._starts(big, size)
        enlarged = np.stack(
            [
                np.asarray(Image.fromarray(f).resize((big, big), Image.Resampling.BICUBIC))
                for f in frames
            ]
        )
        crops = np.stack(
            [
                enlarged[i, y : y + size, x : x + size]
                for i in range(n)
                for y in starts
                for x in starts
            ]
        )
        tiles = self.base.infer(crops)
        # 2. Whole-frame log-depth at the enlarged size, the reference each tile is aligned to.
        reference = np.repeat(
            np.repeat(np.log(np.clip(whole.depth, 1e-6, None)), self.scale, 1), self.scale, 2
        )
        trusted = np.repeat(np.repeat(whole.valid, self.scale, 1), self.scale, 2)
        weight = self._weights(size)
        fused = np.zeros((n, big, big))
        total = np.zeros((n, big, big))
        for index in range(len(crops)):
            i, rest = divmod(index, len(starts) ** 2)
            y, x = starts[rest // len(starts)], starts[rest % len(starts)]
            window = (i, slice(y, y + size), slice(x, x + size))
            log_tile = np.log(np.clip(tiles.depth[index], 1e-6, None))
            both = tiles.valid[index] & trusted[window]
            a, b = self._align(log_tile[both], reference[window][both])
            w = weight * tiles.valid[index]
            fused[window] += w * (a * log_tile + b)
            total[window] += w
        # 3. Fused depth where tiles are trusted, the whole-frame pass elsewhere.
        covered = total > 1e-6
        log_depth = np.where(covered, fused / np.maximum(total, 1e-6), reference)
        depth = np.exp(log_depth)
        valid = covered | trusted
        focal_big = whole.focal_px.astype(np.float64) * self.scale
        normal = self._normals.estimate(np.where(valid, depth, 1.0), focal_big)
        depth, normal, valid = EdgePreservingDownsampler(self.scale).downsample(
            depth, normal, valid
        )
        return GeometryLabels(depth.astype(np.float32), normal, valid, whole.focal_px)

    def _starts(self, big: int, size: int) -> list[int]:
        """Tile origins: ``overlap`` apart and always ending flush with the border."""
        stride = max(1, int(round(size * (1 - self.overlap))))
        starts = list(range(0, big - size, stride)) + [big - size]
        return sorted(set(starts))

    def _weights(self, size: int) -> np.ndarray:
        """Highest in the middle, falling linearly over the overlap to a small value at the border."""
        ramp_len = max(1, int(size * self.overlap))
        ramp = np.ones(size)
        edge = np.linspace(0.05, 1.0, ramp_len)
        ramp[:ramp_len], ramp[-ramp_len:] = edge, edge[::-1]
        return np.outer(ramp, ramp)

    @staticmethod
    def _align(source: np.ndarray, target: np.ndarray) -> tuple[float, float]:
        """Least-squares ``a, b`` with ``a * source + b ~ target``; a pure shift when the tile is
        flat or nearly empty (a scale fitted on one depth would be meaningless)."""
        if source.size < 32 or source.std() < 1e-3:
            return 1.0, float(np.median(target - source)) if source.size else 0.0
        a = float(
            np.clip(np.polyfit(source, target, 1)[0], 0.5, 2.0)
        )  # a tile cannot flip or crush depth
        return a, float(np.median(target - a * source))
