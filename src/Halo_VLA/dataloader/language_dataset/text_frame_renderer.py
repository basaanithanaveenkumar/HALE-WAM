"""Draw a piece of text onto a white picture."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont


class TextFrameRenderer:
    """Turns a short text into an RGB picture: black text, centred, on a white background.

    This is how a text-only dataset gets frames for the world model: the "frame" of a chunk of
    words is simply those words written on white.

    Args:
        img_size: width and height of the picture in pixels.
        font_size: height of the letters in pixels.
        margin: empty border kept free on every side.
    """

    BACKGROUND = (255, 255, 255)
    INK = (0, 0, 0)

    def __init__(self, img_size: int = 224, font_size: int = 28, margin: int = 12) -> None:
        self.img_size = img_size
        self.margin = margin
        self.font_size = font_size
        self.line_height = int(font_size * 1.25)
        self._font: ImageFont.FreeTypeFont | None = None

    @property
    def font(self) -> ImageFont.FreeTypeFont:
        """Pillow's built-in scalable font (ships with Pillow, so there is no font file to install)."""
        if self._font is None:
            self._font = ImageFont.load_default(size=self.font_size)
        return self._font

    def __getstate__(self) -> dict:
        """Leave the font out when pickled: loader workers that start by spawning cannot copy it."""
        state = self.__dict__.copy()
        state["_font"] = None  # each process loads its own, on first use
        return state

    def render(self, text: str) -> Image.Image:
        """Return the picture of ``text``."""
        # 1. A white canvas.
        image = Image.new("RGB", (self.img_size, self.img_size), self.BACKGROUND)
        draw = ImageDraw.Draw(image)

        # 2. Break the text into lines that fit between the margins.
        lines = self._wrap(text, self.img_size - 2 * self.margin)

        # 3. Write the lines one under the other, the block centred vertically.
        top = (self.img_size - len(lines) * self.line_height) // 2
        for number, line in enumerate(lines):
            width = self.font.getlength(line)
            left = (self.img_size - width) / 2
            draw.text((left, top + number * self.line_height), line, font=self.font, fill=self.INK)
        return image

    def _wrap(self, text: str, max_width: float) -> list[str]:
        """Greedy word wrap: add words to a line until the next one no longer fits."""
        lines: list[str] = []
        current = ""
        for word in text.split():
            candidate = f"{current} {word}".strip()
            if current and self.font.getlength(candidate) > max_width:
                lines.append(current)  # the word does not fit: close this line, start a new one
                current = word
            else:
                current = candidate
        if current:
            lines.append(current)
        return lines
