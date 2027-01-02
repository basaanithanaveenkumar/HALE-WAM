"""``hale-wam-rl``: on-policy RL on any MuJoCo task (Gymnasium suite, ALOHA, G1).

    hale-wam-rl train --config configs/rl_mujoco/ppo.yaml --env Hopper-v5
    hale-wam-rl train --config configs/rl_mujoco/ppo.yaml --env aloha/push_bar_with_grippers \\
        --set algorithm.clip_range=0.1 train.total_steps=200000
    hale-wam-rl eval --checkpoint outputs/rl_mujoco/run/final.pt
    hale-wam-rl random --config configs/rl_mujoco/ppo.yaml --env Hopper-v5
    hale-wam-rl tasks
"""

from __future__ import annotations

import argparse
import json
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from loguru import logger

from Navik_VLA.rl.config.rl_config import RLConfig
from Navik_VLA.rl.config.rl_config_reader import RLConfigReader
from Navik_VLA.rl.pipelines.mujoco_rl_evaluator import Evaluator
from Navik_VLA.rl.pipelines.mujoco_rl_trainer import Trainer
from Navik_VLA.rl.pipelines.rl_checkpoint import RLCheckpoint
from Navik_VLA.simulation.mujoco.registry import ENV_BACKENDS
from Navik_VLA.simulation.mujoco.task_catalog import TaskCatalog


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("train", "train a policy"), ("random", "score random actions")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--config", required=True)
        command.add_argument("--env", help="Gymnasium id, or aloha/<task> / g1/<task>")
        command.add_argument("--set", nargs="*", default=[], help="key.path=value overrides")
    evaluate = commands.add_parser("eval", help="score a saved policy")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--episodes", type=int, default=None)
    commands.add_parser("tasks", help="list every task")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run one command and print its result as JSON."""
    args = parse_args(argv)
    if args.command == "tasks":
        logger.info("\n{}", "\n".join(TaskCatalog.gymnasium_ids() + TaskCatalog.hale_sim_ids()))
        return

    if args.command == "eval":
        state = RLCheckpoint.load(args.checkpoint)
        config = RLConfig.model_validate(state["config"])
        if args.episodes:
            config.train.eval_episodes = args.episodes
        trainer = Trainer(config)
        trainer.load(args.checkpoint)
        result = trainer.evaluator.evaluate(trainer.act)
        trainer.close()
    else:
        config = RLConfigReader().read(args.config, args.set, args.env)
        if args.command == "train":
            trainer = Trainer(config)
            try:
                result = trainer.train()
            finally:
                trainer.close()
        else:
            rng = np.random.default_rng(config.train.seed)
            evaluator = Evaluator(
                ENV_BACKENDS.get(config.env.backend)(config.env), config.train.eval_episodes
            )
            size = evaluator.env.action_space.shape
            result = evaluator.evaluate(lambda _: rng.uniform(-1.0, 1.0, size))
            evaluator.close()
    logger.success("{}: {}", args.command, result)
    logger.info("{}", json.dumps(result))


if __name__ == "__main__":
    main()
