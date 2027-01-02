"""``hale-wam-bimanual``: demos -> bc -> eval -> rl -> eval on the bimanual ALOHA task."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

from hale_core.config import load_registered_config
from loguru import logger

from Navik_VLA.core.device import get_device, resolve_device
from Navik_VLA.core.exceptions import NavikVLAError
from Navik_VLA.rl.algorithms.ppo_trainer import PPOTrainer
from Navik_VLA.rl.bc.bc_trainer import BCTrainer
from Navik_VLA.rl.config import BimanualConfig
from Navik_VLA.rl.policy.actor import Actor
from Navik_VLA.rl.policy.critic import Critic
from Navik_VLA.rl.policy.policy_checkpoint import PolicyCheckpoint
from Navik_VLA.rl.rollout.evaluator import Evaluator
from Navik_VLA.rl.rollout.rollout_pool import RolloutPool
from Navik_VLA.simulation.bimanual.bimanual_env import BimanualEnv
from Navik_VLA.simulation.bimanual.datagen.demo_dataset import DemoDataset
from Navik_VLA.simulation.bimanual.datagen.demo_generator import DemoGenerator
from Navik_VLA.metrics.diagnostics.param_count import log_module_parameters
from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/rl/bimanual.yaml")
    common.add_argument("--device", default="auto", type=get_device)
    common.add_argument(
        "--vis",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Write quadrant.gif, rollout_model_view.gif, and rollout_task.gif (enabled by default).",
    )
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
        device = resolve_device(getattr(args, "device", "auto"))
        actor, critic = BCTrainer(config.bc, device=device).train(DemoDataset.load(config.datagen.path))
        PolicyCheckpoint.save(config.bc.checkpoint, actor, critic)
        logger.info("saved {}", config.bc.checkpoint)
        if getattr(args, "vis", True):
            EpochVisualizer().render_bimanual_actor(
                Path(config.bc.checkpoint).parent,
                actor,
                config.scene,
                config.env,
                seed=config.eval.first_seed,
                model_name="HALE-WAM BC",
            )
    elif args.command == "eval":
        actor, _ = PolicyCheckpoint.load(args.ckpt)
        with RolloutPool(config.scene, config.env, args.workers) as pool:
            logger.info("{}: {}", args.ckpt, Evaluator(pool, config.eval).evaluate(actor))
        if getattr(args, "vis", True):
            bc_ckpt = Path(config.bc.checkpoint)
            bc_actor = (
                PolicyCheckpoint.load(bc_ckpt)[0]
                if bc_ckpt.is_file() and Path(args.ckpt).resolve() != bc_ckpt.resolve()
                else None
            )
            EpochVisualizer().render_bimanual_actor(
                Path(args.ckpt).parent,
                actor,
                config.scene,
                config.env,
                bc_actor=bc_actor,
                seed=config.eval.first_seed,
                model_name=f"HALE-WAM ({Path(args.ckpt).stem})",
            )
    else:
        device = resolve_device(getattr(args, "device", "auto"))
        ckpt_path = args.ckpt or (config.bc.checkpoint if getattr(config, "bc_warm_start", False) else None)
        if ckpt_path is not None and Path(ckpt_path).is_file():
            actor, critic = PolicyCheckpoint.load(ckpt_path)
            before_actor = deepcopy(actor)
        else:
            actor = Actor(BimanualEnv.OBS_DIM, BimanualEnv.ACT_DIM)
            critic = Critic(BimanualEnv.OBS_DIM)
            before_actor = deepcopy(actor)
            logger.info("initializing bimanual PPO policy directly without Behavior Cloning warm-start")
        actor = actor.to(device)
        critic = critic.to(device)
        log_module_parameters(actor, model_name="Actor (Bimanual RL)", logger_fn=logger)
        log_module_parameters(critic, model_name="Critic (Bimanual RL)", logger_fn=logger)
        workers = args.workers or config.ppo.workers
        with RolloutPool(config.scene, config.env, workers) as pool:
            evaluator = Evaluator(pool, config.eval)
            baseline = evaluator.evaluate(actor)
            logger.info("baseline before RL: {}", baseline)
            PPOTrainer(actor, critic, pool, config.ppo).train()
            logger.info("A/B  before: {}  |  after: {}", baseline, evaluator.evaluate(actor))
        if getattr(args, "vis", True):
            used_bc = bool(args.ckpt or getattr(config, "bc_warm_start", False))
            EpochVisualizer().render_bimanual_actor(
                Path(config.ppo.checkpoint).parent,
                actor,
                config.scene,
                config.env,
                bc_actor=before_actor,
                seed=config.eval.first_seed,
                model_name="HALE-WAM PPO",
                before_title="BEFORE RL · BEHAVIOR CLONING" if used_bc else "BEFORE RL · INIT",
                after_title="AFTER RL · PPO",
                header_title="Behavior Cloning vs. After RL PPO" if used_bc else "Initial Policy vs. After RL PPO",
            )


def main(argv: list[str] | None = None) -> None:
    """Load the config and run the chosen stage; expected errors exit with a message."""
    args = parse_args(argv)
    try:
        run(args, load_registered_config(args.config, schema="bimanual_rl"))
    except (NavikVLAError, FileNotFoundError) as error:
        logger.error("{}", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
