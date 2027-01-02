"""Depth and normal labels for every frame of every video, generated once and kept on disk."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Navik_VLA.data.datasets.droid_dataset.frame_store import FrameStore
from Navik_VLA.data.generation.geometry_encoding import encode_depth
from Navik_VLA.data.generation.teachers import (
    GEOMETRY_TEACHERS,
    GeometryTeacher,
    TiledGeometryTeacher,
)


class GeometryCache:
    """Per-video label files next to a decoded-frame cache, filled the first time they are needed.

    The teacher runs on the same ``img_size`` frames the model sees, so every label lines up
    pixel for pixel with its frame. Per video three memory-mapped files are kept: encoded
    log-depth (``float16``), normals (``int8``, x127) and a validity mask (``bool``). The mask is
    written last, so a half-written video is never mistaken for a finished one.

    Args:
        cache_dir: folder for the decoded frames and the labels.
        img_size: frame size the model trains on.
        teacher: name in :data:`GEOMETRY_TEACHERS`.
        teacher_kwargs: forwarded to the teacher's constructor.
        tile_scale: when 2 or more, wrap the teacher in :class:`TiledGeometryTeacher` with this
            zoom (sharper edges, ``1 + tiles`` passes per frame); ``None`` or 1 runs it once.

    Labels of different teachers or tilings are kept apart: the file names carry both.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        img_size: int,
        teacher: str = "da3",
        teacher_kwargs: dict | None = None,
        tile_scale: int | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.img_size = img_size
        if teacher not in GEOMETRY_TEACHERS:
            raise ValueError(
                f"unknown geometry teacher {teacher!r}; choose from {list(GEOMETRY_TEACHERS)}"
            )
        self.tile_scale = tile_scale if tile_scale and tile_scale > 1 else None
        self.teacher_name = teacher + (f"_tiled{self.tile_scale}" if self.tile_scale else "")
        self._teacher_base = teacher
        self._teacher_kwargs = teacher_kwargs or {}
        self._teacher: GeometryTeacher | None = None  # built only if something is missing
        self._frames = FrameStore(self.cache_dir / "frames", img_size, (0.0,) * 3, (1.0,) * 3)
        self._open: dict[Path, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _paths(self, video_path: Path) -> tuple[Path, Path, Path]:
        base = (
            self.cache_dir
            / video_path.parent.name
            / f"{video_path.stem}_{self.img_size}_{self.teacher_name}"
        )
        return Path(f"{base}_depth.npy"), Path(f"{base}_normal.npy"), Path(f"{base}_valid.npy")

    def is_complete(self, video_path: Path) -> bool:
        """Whether the labels of ``video_path`` exist and are newer than the video."""
        valid = self._paths(video_path)[2]
        return valid.is_file() and valid.stat().st_mtime >= Path(video_path).stat().st_mtime

    def ensure(self, video_path: Path) -> None:
        """Generate the labels of one video unless they are already there."""
        video_path = Path(video_path)
        if self.is_complete(video_path):
            return
        if self._teacher is None:
            self._teacher = GEOMETRY_TEACHERS.get(self._teacher_base)(**self._teacher_kwargs)
            if self.tile_scale:
                self._teacher = TiledGeometryTeacher(self._teacher, scale=self.tile_scale)
        frames = self._frames.frames_uint8(video_path)  # [T, H, W, 3]
        logger.info(
            "labelling {} frames of {} with {}", len(frames), video_path.name, self.teacher_name
        )
        labels = self._teacher.infer(np.asarray(frames))
        self.write(video_path, labels.depth, labels.normal, labels.valid)

    def write(self, video_path: Path, depth: np.ndarray, normal: np.ndarray, valid: np.ndarray) -> None:
        """Store labels made elsewhere (for example the simulator's exact depth) for ``video_path``.

        Args:
            depth: metres ``[T, H, W]``; normal: unit ``[T, H, W, 3]``; valid: ``bool [T, H, W]``.
        """
        valid = valid & np.isfinite(depth) & np.isfinite(normal).all(axis=-1)  # unusable pixels drop out
        encoded = np.where(valid, encode_depth(np.nan_to_num(depth, nan=1.0)), 0.0)
        packed = np.where(valid[..., None], np.rint(np.nan_to_num(normal) * 127.0), 0.0)
        depth_path, normal_path, valid_path = self._paths(Path(video_path))
        for path, array in (
            (depth_path, encoded.astype(np.float16)),
            (normal_path, packed.astype(np.int8)),
            (valid_path, valid),  # last: its presence marks the video as done
        ):
            self._write_atomic(path, array)

    def get(self, video_path: Path, indices: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Labels of the given frames.

        Returns:
            ``geometry [n, 4, H, W]`` (encoded log-depth, then the three normal components in
            ``[-1, 1]``) and ``valid [n, 1, H, W]`` (1 where the teacher is trusted). Indices past
            the end repeat the last frame, like the frames themselves.
        """
        video_path = Path(video_path)
        if video_path not in self._open:
            self.ensure(video_path)
            self._open[video_path] = tuple(
                np.load(p, mmap_mode="r") for p in self._paths(video_path)
            )
        depth, normal, valid = self._open[video_path]
        picked = [min(int(i), len(depth) - 1) for i in indices]
        d = torch.from_numpy(np.asarray(depth[picked], dtype=np.float32)).unsqueeze(
            1
        )  # [n, 1, H, W]
        n = torch.from_numpy(np.asarray(normal[picked], dtype=np.float32) / 127.0).permute(
            0, 3, 1, 2
        )  # [n, 3, H, W]
        v = torch.from_numpy(np.asarray(valid[picked], dtype=np.float32)).unsqueeze(
            1
        )  # [n, 1, H, W]
        return torch.cat([d, n], dim=1), v

    @staticmethod
    def _write_atomic(target: Path, array: np.ndarray) -> None:
        """Save so that readers see a whole file or none, even with several writers."""
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npy")
        np.save(partial, array)
        os.replace(partial, target)
