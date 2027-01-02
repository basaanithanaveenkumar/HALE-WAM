"""``hale-wam-sim-replay``: every camera, exact depth and camera poses for generated episodes.

    PYTHONPATH=outputs/data/sim_code/pylib:src hale-wam-sim-replay --robot aloha \\
        --source outputs/data/aloha_bimanual --out outputs/data/aloha_bimanual_replay --episodes 0:20
"""

from __future__ import annotations

import argparse

from loguru import logger

from Navik_VLA.data.generation.sim_replay import REPLAY_ROBOTS, SimReplayPipeline
from Navik_VLA.evaluation.rollout.sim_backend import SIM_BACKENDS


def main(argv: list[str] | None = None) -> None:
    """Replay a range of episodes and print the commanded-versus-realized gap."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--robot", required=True, choices=list(REPLAY_ROBOTS))
    p.add_argument("--source", required=True, help="the generated LeRobot dataset")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", default="0:20", help="start:stop")
    p.add_argument("--sim_dir", default="outputs/data/sim_code/code")
    p.add_argument("--menagerie_dir", default="ext_pkgs/mujoco_menagerie")
    p.add_argument("--seed", type=int, default=0, help="the generator's --seed")
    args = p.parse_args(argv)

    start, stop = map(int, args.episodes.split(":"))
    backend = SIM_BACKENDS.get(args.robot)(args.sim_dir, args.menagerie_dir)
    robot = REPLAY_ROBOTS.get(args.robot)(backend)
    report = SimReplayPipeline(robot, args.source, args.out, seed=args.seed).run(
        list(range(start, stop))
    )
    gaps = list(report["episodes"].values())
    if gaps:
        for key in gaps[0]:
            logger.success(
                "{}: {:.4f} (mean over {} episodes)",
                key,
                sum(g[key] for g in gaps) / len(gaps),
                len(gaps),
            )
    if report["not_found"]:
        logger.warning("not reproduced: {}", report["not_found"])


if __name__ == "__main__":
    main()
