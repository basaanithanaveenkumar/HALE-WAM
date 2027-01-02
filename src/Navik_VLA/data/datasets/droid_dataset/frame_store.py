"""Decoded video frames kept on disk as memory-mapped arrays."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError


class FrameStore:
    """Decode each video once to a ``uint8 [T, H, W, 3]`` file and read frames from it.

    Holding every decoded frame as float tensors takes about 19 GB per camera for a 32k-frame
    dataset, in every loader worker. A memory-mapped ``uint8`` file is a quarter of that, lives
    on disk, and the operating system shares its pages between workers.
    """

    def __init__(
        self, cache_dir: Path, img_size: int, mean: tuple[float, ...], std: tuple[float, ...]
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.img_size = img_size
        self._mean = torch.tensor(mean).view(1, 3, 1, 1)  # [1, 3, 1, 1]
        self._std = torch.tensor(std).view(1, 3, 1, 1)  # [1, 3, 1, 1]
        self._open: dict[Path, np.ndarray] = {}

    def get(self, video_path: Path, indices: Sequence[int]) -> torch.Tensor:
        """Normalised frames ``[len(indices), 3, H, W]``; indices past the end repeat the last frame."""
        frames = self._array(Path(video_path))
        picked = frames[[min(int(i), len(frames) - 1) for i in indices]]  # [n, H, W, 3] copy
        return self.normalise(picked)

    def frames_uint8(self, video_path: Path) -> np.ndarray:
        """All frames of a video as a memory-mapped ``uint8 [T, H, W, 3]`` array, decoding it first if needed."""
        return self._array(Path(video_path))

    def normalise(self, frames: np.ndarray) -> torch.Tensor:
        """``uint8 [n, H, W, 3]`` -> the model's image scale ``[n, 3, H, W]``."""
        pixels = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
        return (pixels - self._mean) / self._std

    def _array(self, video_path: Path) -> np.ndarray:
        """The memory-mapped frames of one video, decoding it first if needed."""
        if video_path not in self._open:
            cached = (
                self.cache_dir / video_path.parent.name / f"{video_path.stem}_{self.img_size}.npy"
            )
            if not cached.is_file() or cached.stat().st_mtime < video_path.stat().st_mtime:
                self._decode(video_path, cached)
            self._open[video_path] = np.load(cached, mmap_mode="r")
        return self._open[video_path]

    def _decode(self, video_path: Path, target: Path) -> None:
        """Decode ``video_path`` into ``target``; safe when several workers do it at once."""
        import av
        from torchvision.transforms import Resize

        resize = Resize((self.img_size, self.img_size))  # the same resize the other loaders use
        with av.open(str(video_path)) as container:
            frames = [
                np.asarray(resize(frame.to_image().convert("RGB")))
                for frame in container.decode(video=0)
            ]
        if not frames:  # never train on black frames in place of a video that is there
            raise DatasetNotFoundError(f"cannot read any frame of {video_path}")

        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.stem}.{os.getpid()}.tmp.npy")
        np.save(partial, np.stack(frames))
        os.replace(partial, target)  # atomic: readers see a whole file or none
        logger.debug("cached {} frames of {}", len(frames), video_path.name)
