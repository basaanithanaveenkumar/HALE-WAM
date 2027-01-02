"""The colours of the animation: one vivid colour per kind of signal, used everywhere for it."""

from __future__ import annotations

from typing import NamedTuple

Color = tuple[int, int, int]


class Signal(NamedTuple):
    """A signal's colour: ``strong`` for lines and labels, ``pale`` for unlit tokens, ``tint`` behind."""

    strong: Color
    pale: Color
    tint: Color


PAGE: Color = (246, 247, 252)
CARD: Color = (255, 255, 255)
SHADOW: Color = (225, 228, 241)
INK: Color = (24, 24, 40)
HEADING: Color = (82, 88, 110)
SOFT: Color = (140, 147, 168)
RULE: Color = (230, 232, 242)
WHITE: Color = (255, 255, 255)
LABEL: Color = (30, 27, 56)

VIDEO = Signal((124, 58, 237), (221, 214, 254), (245, 243, 255))
TEXT = Signal((37, 99, 235), (191, 219, 254), (238, 245, 255))
STATE = Signal((8, 160, 146), (165, 240, 228), (237, 253, 250))
FUTURE = Signal((230, 44, 134), (251, 202, 228), (253, 241, 248))
ACTION = Signal((244, 104, 12), (254, 212, 165), (255, 246, 235))
GREEN = Signal((22, 163, 74), (187, 240, 205), (240, 253, 244))
NEUTRAL = Signal(SOFT, RULE, (250, 250, 252))

MODEL_START: Color = (79, 70, 229)
MODEL_END: Color = (200, 40, 200)

#: one hue per action dimension
ACTION_SHADES: tuple[Color, ...] = (
    (244, 104, 12), (230, 44, 134), (124, 58, 237), (37, 99, 235), (8, 160, 146), (101, 163, 13), (220, 38, 38),
)
