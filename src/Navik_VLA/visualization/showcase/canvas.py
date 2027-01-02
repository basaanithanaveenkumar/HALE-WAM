"""A drawing surface in page units, rendered at twice the size so curves and text stay smooth."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font

Point = tuple[float, float]


class Canvas:
    """One frame of the animation. All coordinates are page units.

    Args:
        width, height: page size.
    """

    SCALE = 2

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self._image = Image.new("RGB", (width * self.SCALE, height * self.SCALE), color.PAGE)
        self._draw = ImageDraw.Draw(self._image)

    def _s(self, *values: float) -> list[int]:
        return [round(v * self.SCALE) for v in values]

    def image(self) -> Image.Image:
        """The finished page at its own size."""
        return self._image.resize((self.width, self.height), Image.Resampling.LANCZOS)

    def box(self, x: float, y: float, w: float, h: float, *, radius: float = 8, fill=None, outline=None,
            line: float = 1.5) -> None:
        """A rounded rectangle."""
        self._draw.rounded_rectangle(self._s(x, y, x + w, y + h), radius=self._s(radius)[0], fill=fill,
                                     outline=outline, width=self._s(line)[0])

    def card(self, x: float, y: float, w: float, h: float, *, radius: float = 18, fill=color.CARD,
             outline=None, line: float = 2) -> None:
        """A rounded rectangle lifted off the page by a soft shadow."""
        self.box(x + 2, y + 6, w, h, radius=radius, fill=color.SHADOW)
        self.box(x, y, w, h, radius=radius, fill=fill, outline=outline, line=line)

    def glow(self, x: float, y: float, w: float, h: float, signal: color.Signal, *, radius: float = 18) -> None:
        """A thick two-tone ring around a panel: this is what is happening now."""
        self.box(x - 8, y - 8, w + 16, h + 16, radius=radius + 8, outline=signal.pale, line=5)
        self.box(x - 3, y - 3, w + 6, h + 6, radius=radius + 3, outline=signal.strong, line=3)

    def gradient(self, x: float, y: float, w: float, h: float, start: color.Color, end: color.Color, *,
                 radius: float = 18, round_bottom: bool = True) -> None:
        """A left-to-right colour blend in a rounded shape (optionally with a straight bottom edge)."""
        width, height = self._s(w, h)
        share = np.linspace(0.0, 1.0, width)[None, :, None]
        row = (np.array(start) * (1 - share) + np.array(end) * share).astype(np.uint8)
        blend = Image.fromarray(np.repeat(row, height, axis=0))
        mask = Image.new("L", (width, height), 0)
        bottom = height - 1 if round_bottom else height + self._s(radius)[0] * 2
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, width - 1, bottom), radius=self._s(radius)[0], fill=255)
        self._image.paste(blend, tuple(self._s(x, y)), mask)

    def chip(self, x: float, y: float, value: str, fill: color.Color, *, size: float = 17,
             ink: color.Color = color.WHITE, centre: bool = False) -> float:
        """A solid label ``size + 18`` high; returns its width. ``centre`` makes ``x`` its middle."""
        width = self.width_of(value, size, bold=True) + 30
        left = x - width / 2 if centre else x
        self.box(left, y, width, size + 18, radius=(size + 18) / 2, fill=fill)
        self.text(left + width / 2, y + (size + 18) / 2, value, size, ink, bold=True, anchor="mm")
        return width

    def text(self, x: float, y: float, value: str, size: float, tint: color.Color, *, bold: bool = False,
             anchor: str = "la") -> None:
        """Write one line."""
        self._draw.text(self._s(x, y), value, font=get_font(self._s(size)[0], bold=bold), fill=tint, anchor=anchor)

    def width_of(self, value: str, size: float, *, bold: bool = False) -> float:
        """Width of ``value`` in page units."""
        return self._draw.textlength(value, font=get_font(self._s(size)[0], bold=bold)) / self.SCALE

    def line(self, points: list[Point], tint: color.Color, width: float = 2) -> None:
        """A poly-line with rounded joints."""
        if len(points) > 1:
            self._draw.line([tuple(self._s(*p)) for p in points], fill=tint, width=self._s(width)[0], joint="curve")

    def dashed(self, points: list[Point], tint: color.Color, width: float = 2, dash: int = 3, gap: int = 2) -> None:
        """Every ``dash`` segments of a finely sampled poly-line, skipping ``gap``."""
        for start in range(0, len(points) - 1, dash + gap):
            self.line(points[start : start + dash + 1], tint, width)

    def arrow(self, start: Point, end: Point, tint: color.Color, width: float = 3) -> None:
        """A straight line with a head at ``end``."""
        direction = np.subtract(end, start) / max(float(np.hypot(*np.subtract(end, start))), 1e-6)
        side = np.array([-direction[1], direction[0]])
        base = np.array(end) - 11 * direction
        self.line([start, tuple(base)], tint, width)
        self._draw.polygon([tuple(self._s(*p)) for p in (end, base + 6 * side, base - 6 * side)], fill=tint)

    def dot(self, x: float, y: float, radius: float, tint: color.Color) -> None:
        """A filled circle."""
        self._draw.ellipse(self._s(x - radius, y - radius, x + radius, y + radius), fill=tint)

    def picture(self, pixels: np.ndarray, x: float, y: float, w: float, h: float, radius: float = 12) -> None:
        """A photo stretched into a rounded frame."""
        size = tuple(self._s(w, h))
        photo = Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS)
        mask = Image.new("L", size, 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=self._s(radius)[0], fill=255)
        self._image.paste(photo, tuple(self._s(x, y)), mask)


def curve(start: Point, end: Point, samples: int = 60) -> list[Point]:
    """A horizontal S-shaped cubic Bezier from ``start`` to ``end``."""
    (x0, y0), (x3, y3) = start, end
    middle = (x0 + x3) / 2
    t = np.linspace(0.0, 1.0, samples)
    x = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * middle + 3 * (1 - t) * t**2 * middle + t**3 * x3
    y = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t**2 * y3 + t**3 * y3
    return list(zip(x.tolist(), y.tolist()))
