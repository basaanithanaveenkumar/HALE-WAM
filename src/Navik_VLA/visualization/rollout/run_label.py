"""The model and simulator names in the top right corner of a video."""

from __future__ import annotations

from PIL import Image, ImageDraw

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font


class RunLabel:
    """Args:
    simulator: simulator and robot, for example ``MuJoCo · ALOHA 2``.
    model: the model's name.
    """

    def __init__(self, simulator: str, model: str = "HALE-WAM") -> None:
        self.simulator, self.model = simulator, model

    def draw(self, picture: Image.Image, margin: int = 16) -> None:
        """Two right-aligned lines: ``Model`` above ``Simulator``."""
        draw = ImageDraw.Draw(picture)
        right = picture.width - margin
        rows = (("Model", self.model, color.MODEL_START), ("Simulator", self.simulator, color.INK))
        for row, (key, value, fill) in enumerate(rows):
            y = 12 + row * 28
            font = get_font(19, bold=True)
            draw.text((right, y), value, fill, font, anchor="ra")
            left = right - draw.textlength(value, font=font)
            draw.text((left - 8, y + 3), f"{key}:", color.SOFT, get_font(15), anchor="ra")
