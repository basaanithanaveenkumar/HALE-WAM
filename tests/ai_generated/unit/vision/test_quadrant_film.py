"""Unit test for default 4-quadrant training visualization layout."""

from __future__ import annotations

import numpy as np

from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm


def test_batch_quadrant_film_renders_2x2_frames() -> None:
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    pred = ShowcasePrediction(
        instruction="Lift the orange bar.",
        context=[frame, frame],
        future=[frame, frame],
        sampling=[[frame, frame], [frame, frame]],
        state=np.zeros(14, dtype=np.float32),
        true_actions=np.zeros((8, 14), dtype=np.float32),
        predicted_actions=np.ones((8, 14), dtype=np.float32) * 0.25,
        footnote="step 10",
        predicted_answer="lifting",
    )
    rendered = list(BatchQuadrantFilm(pred).frames())
    assert len(rendered) == 2
    img, dur = rendered[-1]
    assert img.size == (1280, 960)
    assert dur == 2200


def test_batch_quadrant_film_animates_even_without_meanflow_steps() -> None:
    frame = np.full((32, 32, 3), 128, dtype=np.uint8)
    pred = ShowcasePrediction(
        instruction="Lift the orange bar.",
        context=[frame, frame, frame],
        future=[frame, frame, frame, frame],
        sampling=[],
        state=np.zeros(14, dtype=np.float32),
        true_actions=np.zeros((8, 14), dtype=np.float32),
        predicted_actions=np.ones((8, 14), dtype=np.float32) * 0.25,
        footnote="no world steps",
        predicted_answer="lifting",
    )
    rendered = list(BatchQuadrantFilm(pred).frames())
    assert len(rendered) >= 4
    assert rendered[-1][1] == 2200
