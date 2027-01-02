"""``hale-wam-rollout``: success rate of a trained policy in the simulator."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from loguru import logger

from Navik_VLA.data.action_tokens.action_tokenizer import ActionTokenizer
from Navik_VLA.core.device import resolve_device
from Navik_VLA.evaluation.model_loader import load_model
from Navik_VLA.evaluation.rollout import SIM_BACKENDS, ChunkPolicy, RolloutEvaluator


def main(argv: list[str] | None = None) -> None:
    """Parse arguments, run the rollouts and print one line per task."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", required=True, choices=list(SIM_BACKENDS))
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--data_root", required=True, help="training dataset; holds meta/joint_stats.json"
    )
    p.add_argument("--sim_dir", default="outputs/data/sim_code/code")
    p.add_argument("--menagerie_dir", default="ext_pkgs/mujoco_menagerie")
    p.add_argument("--out", required=True)
    p.add_argument("--episodes", type=int, default=10, help="per task")
    p.add_argument("--execute_steps", type=int, default=8)
    p.add_argument("--device", default=None)
    p.add_argument("--decoding", choices=("flow", "tokens"), default=None,
                   help="action output; default: tokens for a tokens-only checkpoint, else flow")
    p.add_argument("--visualize", default=True, action=argparse.BooleanOptionalAction,
                   help="render 2x2 ModelViewFilm 4-quadrant GIF by default")
    args = p.parse_args(argv)

    device = resolve_device(args.device)
    backend = SIM_BACKENDS.get(args.robot)(args.sim_dir, args.menagerie_dir)
    model, _ = load_model(args.checkpoint, device)
    meta = Path(args.data_root) / "meta"
    action_tokenizer = None
    if args.decoding == "tokens" or getattr(model.config, "action_decoding", "flow") == "tokens":
        action_tokenizer = ActionTokenizer.load(meta / "action_tokens.json")
    policy = ChunkPolicy(
        model,
        meta / "joint_stats.json",
        device=device,
        decoding=args.decoding,
        action_tokenizer=action_tokenizer,
    )
    results = RolloutEvaluator(
        backend, policy, args.out, execute_steps=args.execute_steps, visualize=args.visualize
    ).evaluate(args.episodes)

    for task, r in results.items():
        logger.info("{:<32} {}/{}", task, r["successes"], r["episodes"])
    total = sum(r["successes"] for r in results.values()), sum(
        r["episodes"] for r in results.values()
    )
    logger.success("overall {}/{} ({:.0%})", *total, total[0] / max(total[1], 1))


if __name__ == "__main__":
    main()
