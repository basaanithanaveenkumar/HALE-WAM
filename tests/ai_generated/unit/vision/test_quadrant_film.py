"""Unit test for default 4-quadrant training visualization layout."""

from __future__ import annotations

import numpy as np

from Halo_VLA.visualization.showcase.prediction import ShowcasePrediction
from Halo_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm, _action_chunk_plot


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
    assert img.size == (1280, 960)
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
    # Past quadrant changes from one history frame to the next while staying in place.
    pixels = [np.asarray(image)[120:360, 64:300] for image, _ in timeline[: len(history)]]
    assert not np.array_equal(pixels[0], pixels[1])
    # Future quadrant shows one horizon frame at a time as playback advances.
    assert film._render_step(0, future_index=0).tobytes() != film._render_step(0, future_index=1).tobytes()


def test_past_frames_fill_the_wide_card() -> None:
    """The history frame is drawn wide across the card, not as a small square with white space."""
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
    # Past card starts at (16, 72); frame is drawn at x=18..598, y=62..332 inside it.
    right_of_square = image[72 + 62 + 135, 16 + 18 + 520]
    assert right_of_square[1] > right_of_square[0] + 30


def test_action_animation_keeps_fixed_axes_while_revealing() -> None:
    """Revealing more action commands must not stretch or rescale the earlier segment."""
    truth = np.stack([np.linspace(0.0, 5.0, 8), np.zeros(8), np.ones(8)], axis=1).astype(np.float32)
    pred = truth + 0.5
    early = np.asarray(_action_chunk_plot(pred, truth, upto=2))
    full = np.asarray(_action_chunk_plot(pred, truth, upto=8))
    rgb = full.astype(int)
    early_rgb = early.astype(int)
    green = (rgb[:, :, 1] > rgb[:, :, 0] + 40) & (rgb[:, :, 1] > rgb[:, :, 2] + 40)
    early_green = (early_rgb[:, :, 1] > early_rgb[:, :, 0] + 40) & (
        early_rgb[:, :, 1] > early_rgb[:, :, 2] + 40
    )
    # The first two commands stay at the left; they do not spread across the whole card.
    assert np.where(early_green)[1].max() < 150
    assert np.where(green)[1].max() > 540
    assert early_green.any() and green.any()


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
    # Future cards (top-right) at the last two ticks show the same final frame.
    last = np.asarray(timeline[-1][0])[72 + 70 : 72 + 330, 648 + 18 : 648 + 278]
    previous = np.asarray(timeline[-2][0])[72 + 70 : 72 + 330, 648 + 18 : 648 + 278]
    assert np.array_equal(last, previous)
    assert last.mean() > 100  # the bright last frame, not the first frame
