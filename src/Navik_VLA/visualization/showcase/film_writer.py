"""Saves a film as a looping GIF, an MP4 and, on request, a sharp animated WebP."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from Navik_VLA.visualization.showcase import palette as color


class FilmWriter:
    """Streams frames into an MP4 while collecting a smaller GIF.

    Args:
        gif_width: width of the GIF.
        fps: frame rate of the MP4; longer durations repeat a frame.
        video: write the MP4 too.
        webp: also write a lossless animated WebP at full size. A GIF has 255 colours, so photos
            turn grainy and, once scaled down, small text blurs; use the WebP for pages people read.
    """

    def __init__(self, gif_width: int | None = 1380, fps: int = 20, video: bool = True,
                 webp: bool = False, webp_quality: int = 100) -> None:
        self.gif_width = gif_width
        self.fps = fps
        self.video = video
        self.webp = webp
        self.webp_quality = webp_quality

    def save(self, frames: Iterable[tuple[Image.Image, int]], path: Path) -> float:
        """Write ``path`` with the suffixes ``.gif``, ``.mp4`` and ``.webp``; returns the length in seconds."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        movie = None
        small: list[Image.Image] = []
        full: list[Image.Image] = []  # kept only for the WebP: full frames take much memory
        durations: list[int] = []
        owed = 0.0  # video frames not yet written, so rounding does not drift
        for picture, milliseconds in frames:
            if self.video:
                if movie is None:
                    movie = self._open(path.with_suffix(".mp4"), picture.size)
                owed += milliseconds * self.fps / 1000
                pixels = np.asarray(picture)[:, :, ::-1]
                while movie is not None and owed >= 1:
                    movie.write(pixels)
                    owed -= 1
            if self.gif_width is None or picture.width == self.gif_width:
                small.append(picture)
            else:
                height = round(picture.height * self.gif_width / picture.width)
                small.append(picture.resize((self.gif_width, height), Image.Resampling.LANCZOS))
            durations.append(milliseconds)
            if self.webp:
                full.append(picture)
        if movie is not None:
            movie.release()
        self._save_gif(small, durations, path.with_suffix(".gif"))
        if self.webp:
            self._save_webp(full, durations, path.with_suffix(".webp"))
        return sum(durations) / 1000

    def _open(self, path: Path, size: tuple[int, int]):
        """An H.264 writer, or MPEG-4 where H.264 is not available; ``None`` if neither opens."""
        import cv2

        for codec in ("avc1", "mp4v"):
            movie = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), self.fps, size)
            if movie.isOpened():
                return movie
        logger.warning("no MP4 encoder available: only the GIF is written")
        return None

    def _save_webp(self, frames: list[Image.Image], durations: list[int], path: Path) -> None:
        """Save animated WebP at full 1840 px resolution (lossless at quality=100, else high-quality lossy)."""
        lossless = self.webp_quality >= 100
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            lossless=lossless,
            quality=min(100, self.webp_quality),
            method=4,
        )

    def _save_gif(self, frames: list[Image.Image], durations: list[int], path: Path) -> None:
        """One shared palette from sample frames and the diagram's own colours, so nothing flickers."""
        chosen = frames[:: max(1, len(frames) // 6)]
        width, height = chosen[0].size
        sheet = Image.new("RGB", (width, height * len(chosen) + 80), color.PAGE)
        for number, frame in enumerate(chosen):
            sheet.paste(frame, (0, number * height))
        signals = (color.VIDEO, color.TEXT, color.STATE, color.FUTURE, color.ACTION, color.GREEN)
        flat = [color.PAGE, color.CARD, color.INK, color.MODEL_START, color.MODEL_END,
                *(tint for signal in signals for tint in signal)]
        for number, tint in enumerate(flat):
            sheet.paste(tint, (number * width // len(flat), height * len(chosen), (number + 1) * width // len(flat), sheet.height))
        palette = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        indexed = [f.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
        indexed[0].save(path, save_all=True, append_images=indexed[1:], duration=durations, loop=0)
