"""``hale-wam-teacher-benchmark``: score geometry teachers on simulator frames with exact depth.

    hale-wam-teacher-benchmark --robots aloha g1 --frames 16 --setups da3 da3_2x da3_tiled

Needs MuJoCo 4 (``outputs/data/sim_code/pylib`` first on ``PYTHONPATH``), the generator code and
the ``mujoco_menagerie`` submodule. Prints one line per setup and robot and can save them as JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from loguru import logger

from Navik_VLA.data.generation.benchmark import SimDepthScenes, TeacherBenchmark
from Navik_VLA.data.generation.teachers import GEOMETRY_TEACHERS, TiledGeometryTeacher

#: setup name -> (registered teacher, constructor arguments, tile scale or None)
SETUPS = {
    "da3": ("da3", {"upscale": 1}, None),
    "da3_2x": ("da3", {"upscale": 2}, None),
    "da3_tiled": ("da3", {"upscale": 2}, 2),
    "moge2": ("moge2", {}, None),
}


def main(argv: list[str] | None = None) -> None:
    """Render the frames once, then score every requested setup on them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--robots", nargs="+", default=["aloha", "g1"], choices=("aloha", "g1"))
    parser.add_argument("--frames", type=int, default=16, help="per robot")
    parser.add_argument("--setups", nargs="+", default=["da3", "da3_2x"], choices=list(SETUPS))
    parser.add_argument("--sim_dir", default="outputs/data/sim_code/code")
    parser.add_argument("--menagerie_dir", default="ext_pkgs/mujoco_menagerie")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", default=None, help="optional JSON file for the results")
    args = parser.parse_args(argv)

    scenes = SimDepthScenes(args.sim_dir, args.menagerie_dir)
    benchmarks = {
        robot: TeacherBenchmark(scenes.frames(robot, args.frames, args.seed))
        for robot in args.robots
    }
    results = []
    for setup in args.setups:
        name, kwargs, tile_scale = SETUPS[setup]
        teacher = GEOMETRY_TEACHERS.get(name)(**kwargs)
        if tile_scale:
            teacher = TiledGeometryTeacher(teacher, scale=tile_scale)
        for robot, benchmark in benchmarks.items():
            scores = benchmark.score(teacher)
            results.append({"setup": setup, "robot": robot, **scores})
            logger.info(
                "{:<10} {:<6} " + "  ".join(f"{k}={{:.3f}}" for k in scores),
                setup,
                robot,
                *scores.values(),
            )
    if args.output:
        Path(args.output).write_text(
            json.dumps({"frames_per_robot": args.frames, "rows": results}, indent=1)
        )
        logger.info("saved {}", args.output)


if __name__ == "__main__":
    main()
