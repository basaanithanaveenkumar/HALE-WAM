"""The fonts of the animation: the DejaVu Sans that ships with matplotlib, on every system."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


@lru_cache(maxsize=None)
def get_font(size: int, bold: bool = False):
    """A TrueType font of ``size`` pixels."""
    from matplotlib import get_data_path

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)
