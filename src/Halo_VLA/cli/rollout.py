"""``hale-wam-rollout``: success rate of a trained policy in the simulator."""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

from Halo_VLA.device import resolve_device
from Halo_VLA.inference.model_loader import load_model
from Halo_VLA.inference.rollout import SIM_BACKENDS, ChunkPolicy, RolloutEvaluator


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run the rollouts and print one line per task."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", required=True, choices=list(SIM_BACKENDS))
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--data_root", required=True, help="training dataset; holds meta/joint_stats.json"
    )
    p.add_argument("--sim_dir", default="outputs/data/sim_code/code")
    p.add_argument("--menagerie_dir", default="outputs/data/mujoco_menagerie")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=10, help="per task")
    p.add_argument("--execute_steps", type=int, default=8)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = resolve_device(args.device)
    backend = SIM_BACKENDS.get(args.robot)(args.sim_dir, args.menagerie_dir)
    model, _ = load_model(args.checkpoint, device)
    policy = ChunkPolicy(model, Path(args.data_root) / "meta" / "joint_stats.json", device=device)
    results = RolloutEvaluator(
        backend, policy, args.out, execute_steps=args.execute_steps
    ).evaluate(args.episodes)

    for task, r in results.items():
        logger.info("{:<32} {}/{}", task, r["successes"], r["episodes"])
    total = sum(r["successes"] for r in results.values()), sum(
        r["episodes"] for r in results.values()
    )
    logger.success("overall {}/{} ({:.0%})", *total, total[0] / max(total[1], 1))


if __name__ == "__main__":
    main()
