"""Unit tests for StageProgressionFilm full-resolution 4-stage side-by-side composer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from Navik_VLA.visualization.rollout.stage_progression_film import StageProgressionFilm


def test_stage_progression_film_preserves_full_resolution(tmp_path: Path) -> None:
    h, w = 64, 80
    stage_files = {}
    for idx, (key, _) in enumerate(StageProgressionFilm.STAGE_ORDER):
        stage_dir = tmp_path / key
        frames = [np.full((h, w, 3), fill_value=40 * (idx + 1), dtype=np.uint8) for _ in range(3)]
        stage_files[key] = StageProgressionFilm.record_stage(stage_dir, key, frames)

    out_gif = StageProgressionFilm.compose_progression(stage_files, tmp_path / "progression.gif", fps=5)
    assert out_gif.is_file()
    import imageio.v2 as imageio

    reader = imageio.get_reader(str(out_gif))
    first = reader.get_data(0)
    # 4 panels side-by-side at full native width + 36px header strip.
    assert first.shape[1] == 4 * w
    assert first.shape[0] == h + 36
