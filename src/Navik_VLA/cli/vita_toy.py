"""``hale-wam-vita-toy``: train and score the VITA action path on the toy task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from hale_core.config.load import load_yaml_tree, validate_config
from loguru import logger

from Navik_VLA.core.config.sections.vita import VitaToyConfig
from Navik_VLA.data.datasets.toy_dots import DotReachTask
from Navik_VLA.core.device import get_device
from Navik_VLA.nn.models.vita import VitaLoss, VitaPolicyBuilder
from Navik_VLA.training.vita_toy_evaluator import VitaToyEvaluator
from Navik_VLA.training.vita_toy_trainer import VitaToyTrainer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="VITA flow matching on a toy task.")
    parser.add_argument("--config", default="configs/vita/toy.yaml")
    parser.add_argument("--steps", type=int, default=None, help="override train.steps")
    parser.add_argument("--seed", type=int, default=None, help="override seed")
    parser.add_argument("--device", default=None, help="override device: cpu, cuda, mps")
    parser.add_argument("--output_dir", default=None, help="override output_dir")
    return parser.parse_args(argv)


def load_config(args: argparse.Namespace) -> VitaToyConfig:
    """The YAML file with the command-line overrides applied."""
    tree = load_yaml_tree(args.config)
    if args.steps is not None:
        tree.setdefault("train", {})["steps"] = args.steps
    for key in ("seed", "device", "output_dir"):
        if getattr(args, key) is not None:
            tree[key] = getattr(args, key)
    return validate_config(tree, VitaToyConfig)


def main(argv: list[str] | None = None) -> dict[str, float]:
    """Train, evaluate, and write ``result.json`` and ``policy.pt``."""
    config = load_config(parse_args(argv))
    device = get_device(config.device)
    torch.manual_seed(config.seed)
    task = DotReachTask(config.horizon, config.image_size)
    policy = VitaPolicyBuilder(config).build()
    train = config.train
    loss = VitaLoss(train.fm_weight, train.ae_weight, train.fla_weight, train.rollout_steps)
    logger.info(
        "{}: {:.2f}M parameters on {}",
        config.name,
        sum(p.numel() for p in policy.parameters()) / 1e6,
        device,
    )
    history = VitaToyTrainer(
        policy,
        loss,
        task,
        batch_size=train.batch_size,
        steps=train.steps,
        learning_rate=train.learning_rate,
        min_learning_rate=train.min_learning_rate,
        weight_decay=train.weight_decay,
        grad_clip=train.grad_clip,
        log_every=train.log_every,
        device=device,
    ).train()
    report = VitaToyEvaluator(task, config.eval_samples, device=device).evaluate(
        policy, tuple(config.eval_steps)
    )
    for name, value in report.items():
        logger.info("{:<18s} {:.4f}", name, value)
    folder = Path(config.output_dir) / config.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(
        json.dumps({"config": config.model_dump(), "history": history, "report": report}, indent=2)
    )
    torch.save(policy.state_dict(), folder / "policy.pt")
    logger.info("saved {}", folder)
    return report


if __name__ == "__main__":
    main()
