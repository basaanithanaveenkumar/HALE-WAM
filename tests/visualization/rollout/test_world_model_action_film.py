"""Targeted test for WorldModelActionFilm DATASET REPLAY badge when success is None."""

from __future__ import annotations

import numpy as np

from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.replan import Replan
from Navik_VLA.visualization.rollout.run_label import RunLabel
from Navik_VLA.visualization.rollout.world_model_action_film import WorldModelActionFilm


def test_world_model_action_film_dataset_replay_badge() -> None:
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    replan = Replan(
        step=0,
        history=[frame],
        future=[frame],
        reply="ok",
        chunk=np.zeros((4, 20), dtype=np.float32),
        gt_chunk=np.zeros((4, 20), dtype=np.float32),
        gt_future=[frame],
    )
    rec = EpisodeRecording(
        task="egocentric_hand",
        instruction="test",
        success=None,
        frames=[frame, frame],
        positions=[np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)],
        states=[np.zeros(20, dtype=np.float32), np.zeros(20, dtype=np.float32)],
        replans=[replan],
        expert=np.zeros((2, 20), dtype=np.float32),
    )
    film = WorldModelActionFilm(rec, RunLabel("ds", "model"))
    img = film._picture(1, replan, future_index=0, finished=True)
    # Neutral slate badge (71, 85, 105) must appear at (840, 22), not green SUCCESS.
    px = img.getpixel((840, 22))
    assert px == (71, 85, 105), f"expected slate DATASET REPLAY badge, got {px}"
