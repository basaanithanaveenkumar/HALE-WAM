"""``hale-wam-rollout-film``: videos of a trained policy performing a task in the simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

from Navik_VLA.core.device import resolve_device
from Navik_VLA.evaluation.model_loader import load_model
from Navik_VLA.evaluation.rollout import SIM_BACKENDS, ChunkPolicy, RolloutEvaluator
from Navik_VLA.visualization.rollout import (
    EpisodeRecorder,
    HandPathView,
    ModelViewFilm,
    RunLabel,
    SceneCamera,
    TaskFilm,
)
from Navik_VLA.visualization.showcase.film_writer import FilmWriter

#: the two cameras of the task video, per robot
CAMERAS = {"aloha": ["overhead_cam", "teleoperator_pov"]}


def main(argv: list[str] | None = None) -> None:
    """Search each task for a successful episode, then write both videos of it."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", required=True, choices=list(CAMERAS))
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--sim_dir", default="outputs/data/sim_code/code")
    p.add_argument("--menagerie_dir", default="outputs/data/mujoco_menagerie")
    p.add_argument("--out", required=True)
    p.add_argument("--attempts", type=int, default=20, help="scenes tried per task")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    device = resolve_device(args.device)
    backend = SIM_BACKENDS.get(args.robot)(args.sim_dir, args.menagerie_dir)
    model, _ = load_model(args.checkpoint, device)
    meta = Path(args.data_root) / "meta"
    policy = ChunkPolicy(model, meta / "joint_stats.json", device=device)
    recorder = EpisodeRecorder(backend, policy)
    writer = FilmWriter(gif_width=960)
    out = Path(args.out)
    label = RunLabel(backend.display_name)

    for task in args.tasks:
        # 1. Find a scene the policy solves (the evaluator's unseen scenes, same order).
        number = backend.task_names.index(task)
        tried, seed = 0, None
        for attempt in range(args.attempts):
            candidate = (RolloutEvaluator.SEED_NAMESPACE, number, attempt)
            episode = recorder.record(task, candidate, imagine=False)
            if episode is None:
                continue
            tried += 1
            if episode.success:
                seed = candidate
                break
        if seed is None:
            logger.warning("{}: no success in {} episodes, no video", task, tried)
            continue
        logger.info("{}: success on episode {} of those tried", task, tried)

        # 2. Record that episode again with the imagined frames and text, then draw both videos.
        episode = recorder.record(task, seed)
        hand_view = HandPathView(episode, *backend.physics, backend.hands)
        film = ModelViewFilm(episode, hand_view, label)
        writer.save(film.frames(), out / f"{task}_model_view")
        hand_view.close()
        camera = SceneCamera(*backend.physics, CAMERAS[args.robot])
        writer.save(TaskFilm(episode, camera, label).frames(), out / f"{task}_task")
        camera.close()
        logger.success("{}: videos in {} (success={})", task, out, episode.success)


if __name__ == "__main__":
    main()
