"""Unit tests for the default 4-quadrant training visualization layout."""

from __future__ import annotations

import numpy as np

from Navik_VLA.visualization.rollout.lerobot_action_plot import LeRobotActionChunkPlot
from Navik_VLA.visualization.rollout.model_view_film import BOXES, HEIGHT, WIDTH
from Navik_VLA.visualization.showcase.prediction import ShowcasePrediction
from Navik_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm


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
    assert len(rendered) == 3  # 2 denoise ticks (frame 0) + 1 playback tick (frame 1)
    img, dur = rendered[-1]
    assert img.size == (WIDTH, HEIGHT)
    assert dur == BatchQuadrantFilm.HOLD_MS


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
    assert rendered[-1][1] == BatchQuadrantFilm.HOLD_MS


def test_frames_play_in_place_instead_of_tiling_thumbnails() -> None:
    """History and future frames must animate in place, one frame per tick."""
    history = [np.full((32, 32, 3), value, dtype=np.uint8) for value in (20, 120, 220)]
    future = [np.full((32, 32, 3), value, dtype=np.uint8) for value in (40, 140)]
    pred = ShowcasePrediction(
        instruction="Lift.",
        context=history,
        future=future,
        sampling=[[frame] for frame in future],
        state=np.zeros(14, dtype=np.float32),
        true_actions=np.zeros((8, 14), dtype=np.float32),
        predicted_actions=np.zeros((8, 14), dtype=np.float32),
        footnote="video check",
        predicted_answer="lifting",
    )
    film = BatchQuadrantFilm(pred)
    timeline = list(film.frames())
    assert len(timeline) >= len(history)
    pixels = [np.asarray(image)[134:424, 34:682] for image, _ in timeline[: len(history)]]
    assert not np.array_equal(pixels[0], pixels[1])
    assert film._render_step(0, future_index=0).tobytes() != film._render_step(0, future_index=1).tobytes()


def test_past_frames_fill_the_wide_card() -> None:
    """The history frame is drawn wide across the 648px card, not as a small square."""
    green = np.full((32, 32, 3), (0, 180, 0), dtype=np.uint8)
    pred = ShowcasePrediction(
        instruction="Lift.",
        context=[green],
        future=[green],
        sampling=[[green]],
        state=np.zeros(14, dtype=np.float32),
        true_actions=np.zeros((4, 14), dtype=np.float32),
        predicted_actions=np.zeros((4, 14), dtype=np.float32),
        footnote="wide past",
        predicted_answer="lifting",
    )
    image = np.asarray(BatchQuadrantFilm(pred)._render_step(0, horizon=1))
    right_of_square = image[72 + 62 + 135, 16 + 18 + 560]
    assert right_of_square[1] > right_of_square[0] + 30


def test_lerobot_action_plot_cursor_advances_without_rescaling_curves() -> None:
    """Advancing playback cursor moves the indicator left-to-right on fixed multi-joint axes."""
    truth = np.stack([np.linspace(0.0, 5.0, 8), np.zeros(8), np.ones(8)], axis=1).astype(np.float32)
    pred = truth + 0.5
    plotter = LeRobotActionChunkPlot(width=916, height=344, max_dims=6)
    early = np.asarray(plotter.render(pred, truth, cursor_idx=1))
    late = np.asarray(plotter.render(pred, truth, cursor_idx=6))
    assert not np.array_equal(early, late)
    # Green ground-truth curve pixels span into the late region even on early ticks.
    green = (early[:, :, 1].astype(int) > early[:, :, 0].astype(int) + 40)
    assert green.any()


def test_future_playback_holds_the_last_frame_instead_of_rewinding() -> None:
    history = [np.full((32, 32, 3), 20, dtype=np.uint8)] * 5
    first = np.full((32, 32, 3), 40, dtype=np.uint8)
    second = np.full((32, 32, 3), 200, dtype=np.uint8)
    pred = ShowcasePrediction(
        instruction="Lift.",
        context=history,
        future=[first, second],
        sampling=[[first, first], [first, second]],
        state=np.zeros(14, dtype=np.float32),
        true_actions=np.zeros((4, 14), dtype=np.float32),
        predicted_actions=np.zeros((4, 14), dtype=np.float32),
        footnote="hold last",
        predicted_answer="lifting",
    )
    timeline = list(BatchQuadrantFilm(pred).frames())
    assert len(timeline) == len(history)
    fx, fy, _, _ = BOXES["future"]
    last = np.asarray(timeline[-1][0])[fy + 66 : fy + 356, fx + 48 : fx + 438]
    previous = np.asarray(timeline[-2][0])[fy + 66 : fy + 356, fx + 48 : fx + 438]
    assert np.array_equal(last, previous)
    assert last.mean() > 100
