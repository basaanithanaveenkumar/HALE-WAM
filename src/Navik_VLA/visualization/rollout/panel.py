"""Small drawing helpers shared by the rollout videos."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.visualization.showcase import palette as color
from Navik_VLA.visualization.showcase.fonts import get_font


class Panel:
    """A white card with a coloured title tag, drawn onto a picture."""

    def __init__(self, picture: Image.Image, box: tuple[int, int, int, int]) -> None:
        self.picture = picture
        self.draw = ImageDraw.Draw(picture)
        self.left, self.top, self.right, self.bottom = box

    def card(self, title: str, signal: color.Signal, note: str = "") -> None:
        """Background, title tag and a grey note beside it."""
        self.draw.rounded_rectangle(
            (self.left, self.top, self.right, self.bottom), 16, color.CARD, color.RULE, 2
        )
        font = get_font(17, bold=True)
        width = self.draw.textlength(title, font=font)
        x, y = self.left + 16, self.top + 14
        self.draw.rounded_rectangle((x, y, x + width + 24, y + 30), 15, signal.strong)
        self.draw.text((x + 12, y + 5), title, color.WHITE, font)
        self.draw.text((x + width + 38, y + 7), note, color.SOFT, get_font(14))

    def image(
        self, pixels: np.ndarray, x: int, y: int, size: int, border=color.RULE, height: int | None = None
    ) -> None:
        """A frame at ``(x, y)`` inside the card; square unless ``height`` is given."""
        height = size if height is None else height
        picture = Image.fromarray(pixels).resize((size, height), Image.Resampling.LANCZOS)
        self.picture.paste(picture, (self.left + x, self.top + y))
        self.draw.rectangle(
            (
                self.left + x - 2,
                self.top + y - 2,
                self.left + x + size + 1,
                self.top + y + height + 1,
            ),
            outline=border,
            width=2,
        )

    def text(self, x: int, y: int, words: str, size=14, fill=color.HEADING, bold=False) -> None:
        self.draw.text((self.left + x, self.top + y), words, fill, get_font(size, bold))

    def paragraph(self, x: int, y: int, words: str, width: int, size=16, fill=color.INK) -> int:
        """Word-wrapped text; returns the ``y`` below it."""
        font = get_font(size)
        for block in words.split("\n"):
            line = ""
            for word in block.split():
                attempt = f"{line} {word}".strip()
                if line and self.draw.textlength(attempt, font=font) > width:
                    self.text(x, y, line, size, fill)
                    line, y = word, y + size + 7
                else:
                    line = attempt
            self.text(x, y, line, size, fill)
            y += size + 7
        return y
