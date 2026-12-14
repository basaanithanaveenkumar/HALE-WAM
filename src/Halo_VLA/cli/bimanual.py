"""``hale-wam-bimanual``: demos -> bc -> eval -> rl -> eval on the bimanual ALOHA task."""

from __future__ import annotations

import argparse

from hale_core.config import load_registered_config
from loguru import logger

from Halo_VLA.exceptions import HaloVLAError
from Halo_VLA.rl.algorithms.ppo_trainer import PPOTrainer
from Halo_VLA.rl.bc.bc_trainer import BCTrainer
from Halo_VLA.rl.config import BimanualConfig
from Halo_VLA.rl.policy.policy_checkpoint import PolicyCheckpoint
from Halo_VLA.rl.rollout.evaluator import Evaluator
from Halo_VLA.rl.rollout.rollout_pool import RolloutPool
from Halo_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Halo_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset
from Halo_VLA.simulation.bimanual.datagen.demo_generator import DemoGenerator
from Halo_VLA.utils import log_module_parameters


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/rl/bimanual.yaml")
    parser = argparse.ArgumentParser(description="Behaviour cloning then PPO on a bimanual task.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demos", parents=[common], help="generate demonstrations in simulation")
    commands.add_parser("bc", parents=[common], help="behaviour cloning from the demonstrations")
    evaluate = commands.add_parser("eval", parents=[common], help="score a checkpoint")
    evaluate.add_argument("--ckpt", required=True)
    evaluate.add_argument("--workers", type=int, default=1)
    rl = commands.add_parser("rl", parents=[common], help="PPO fine-tuning from a checkpoint")
    rl.add_argument("--ckpt", default=None, help="starting checkpoint; default: bc.checkpoint")
    rl.add_argument("--workers", type=int, default=None, help="default: ppo.workers")
    return parser.parse_args(argv)


def run(args: argparse.Namespace, config: BimanualConfig) -> None:
    """Run one stage."""
    if args.command == "demos":
        generator = DemoGenerator(BimanualEnv(config.scene, config.env), config.datagen)
        generator.generate().save(config.datagen.path)
        logger.info("saved {}", config.datagen.path)
    elif args.command == "bc":
        actor, critic = BCTrainer(config.bc).train(DemoDataset.load(config.datagen.path))
        PolicyCheckpoint.save(config.bc.checkpoint, actor, critic)
        logger.info("saved {}", config.bc.checkpoint)
    elif args.command == "eval":
        actor, _ = PolicyCheckpoint.load(args.ckpt)
        with RolloutPool(config.scene, config.env, args.workers) as pool:
            logger.info("{}: {}", args.ckpt, Evaluator(pool, config.eval).evaluate(actor))
    else:
        actor, critic = PolicyCheckpoint.load(args.ckpt or config.bc.checkpoint)
        log_module_parameters(actor, model_name="Actor (Bimanual RL)", logger_fn=logger)
        log_module_parameters(critic, model_name="Critic (Bimanual RL)", logger_fn=logger)
        workers = args.workers or config.ppo.workers
        with RolloutPool(config.scene, config.env, workers) as pool:
            evaluator = Evaluator(pool, config.eval)
            baseline = evaluator.evaluate(actor)
            logger.info("baseline before RL: {}", baseline)
            PPOTrainer(actor, critic, pool, config.ppo).train()
            logger.info("A/B  before: {}  |  after: {}", baseline, evaluator.evaluate(actor))


def main(argv: list[str] | None = None) -> None:
    """Load the config and run the chosen stage; expected errors exit with a message."""
    args = parse_args(argv)
    try:
        run(args, load_registered_config(args.config, schema="bimanual_rl"))
    except (HaloVLAError, FileNotFoundError) as error:
        logger.error("{}", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
