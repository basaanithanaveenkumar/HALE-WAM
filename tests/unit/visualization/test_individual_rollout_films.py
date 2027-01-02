"""Unit tests for full-resolution individual stage rollout GIFs and non-clipping TaskFilm headers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer
from Navik_VLA.visualization.rollout.episode_recording import EpisodeRecording
from Navik_VLA.visualization.rollout.run_label import RunLabel
from Navik_VLA.visualization.rollout.task_film import GAP, SIZE, TaskFilm
from Navik_VLA.visualization.showcase.film_writer import FilmWriter


class _FakeSceneCamera:
    def __init__(self, model=None, data=None, cameras=None) -> None:
        self.cameras = list(cameras or ["overhead_cam", "teleoperator_pov"])

    def views(self, _position) -> list[np.ndarray]:
        return [np.full((64, 64, 3), 120, dtype=np.uint8) for _ in self.cameras]

    def close(self) -> None:
        pass


def _make_recording(instruction: str = "Grasp the orange bar and move it to the goal.") -> EpisodeRecording:
    frame = np.full((64, 64, 3), 90, dtype=np.uint8)
    return EpisodeRecording(
        task="transfer",
        instruction=instruction,
        success=False,
        frames=[frame, frame, frame],
        positions=[np.zeros(4), np.ones(4), np.full(4, 2.0)],
        states=[np.zeros(4), np.zeros(4), np.zeros(4)],
        replans=[],
        expert=np.zeros((3, 4)),
    )


def test_film_writer_preserves_native_resolution(tmp_path: Path) -> None:
    native = Image.new("RGB", (321, 213), (30, 60, 90))
    out = tmp_path / "native"
    FilmWriter(gif_width=None, video=False).save([(native, 100), (native, 100)], out)
    gif = Image.open(out.with_suffix(".gif"))
    assert gif.size == (321, 213)


def test_task_film_single_title_full_width_and_instruction_fits() -> None:
    long_instr = (
        "Grasp the orange bar with both ALOHA arms and move it cleanly to the goal position "
        "without dropping it or colliding with the table edge."
    )
    cam = _FakeSceneCamera()
    film = TaskFilm(
        _make_recording(long_instr),
        cam,
        RunLabel("MuJoCo · ALOHA 2", "visionpsy2-490m"),
        single_title="AFTER PRETRAIN · EPOCH 2",
        single_badge_fill=(37, 99, 235),
        header_title="After Pretrain · Policy Rollout",
    )
    frame, _ = next(film.frames(every=2))
    expected_w = 2 * SIZE + 3 * GAP
    assert frame.width == expected_w
    draw = ImageDraw.Draw(frame)
    font = film._fit_font(draw, f"“{long_instr}”", expected_w - 2 * GAP, 23)
    bbox = draw.textbbox((0, 0), f"“{long_instr}”", font=font)
    assert (bbox[2] - bbox[0]) <= expected_w - 2 * GAP


def test_epoch_visualizer_renders_individual_before_and_after_gifs(tmp_path: Path, monkeypatch) -> None:
    from Navik_VLA.visualization import epoch_visualizer as ev_mod

    rec_before = _make_recording()
    rec_after = _make_recording()
    fake_env = SimpleNamespace(model=None, data=None)

    monkeypatch.setattr(ev_mod, "SceneCamera", _FakeSceneCamera)
    vis = EpochVisualizer(gif_width=640)
    vis._baseline_recording = rec_before
    monkeypatch.setattr(vis, "_build_recording", lambda *a, **kw: (rec_after, fake_env))

    written = vis.render_rollouts(
        tmp_path,
        model_name="visionpsy2-490m",
        rollout_task=True,
        rollout_model_view=False,
        epoch=2,
        stage_label="PRETRAIN",
    )
    names = {p.name for p in written}
    assert "rollout_before_pretrain.gif" in names
    assert "rollout_after_pretrain.gif" in names
    assert "rollout_task.gif" in names

    expected_w = 2 * SIZE + 3 * GAP
    assert Image.open(tmp_path / "rollout_before_pretrain.gif").width == expected_w
    assert Image.open(tmp_path / "rollout_after_pretrain.gif").width == expected_w
    assert Image.open(tmp_path / "rollout_task.gif").width == 640


def test_dataset_model_view_uses_action_curve_view_and_dataset_truth_label() -> None:
    from dataclasses import replace
    from Navik_VLA.visualization.rollout.action_curve_view import ActionCurveView
    from Navik_VLA.visualization.rollout.model_view_film import ModelViewFilm
    from Navik_VLA.visualization.rollout.replan import Replan

    base = _make_recording("Stack the cup")
    rec = replace(
        base,
        expert=np.linspace(0.0, 1.0, 20 * 6, dtype=np.float32).reshape(20, 6),
        replans=[
            Replan(
                step=0,
                history=base.frames[:3],
                future=base.frames[:3],
                reply="predicting cup stack",
                chunk=np.linspace(0.1, 0.9, 16 * 6, dtype=np.float32).reshape(16, 6),
                future_depth=base.frames[:3],
            )
        ],
    )
    film = ModelViewFilm(
        rec,
        ActionCurveView(rec, fps=15),
        RunLabel("pretrain_mix", "visionpsy2-490m"),
        truth_label="ground truth (dataset)",
        gt_legend="● ground truth (dataset)",
    )
    frame, _ = next(film.frames(every=2))
    assert frame.size == (1680, 960)
