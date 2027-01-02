"""``hale-wam-droid-compare``: speed and accuracy of finished DROID runs, and of a VITA head."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from hale_core.config.load import load_yaml_tree, validate_config
from loguru import logger

from Navik_VLA.evaluation.benchmark import DroidEpisode, EpisodeScorer
from Navik_VLA.evaluation.benchmark.head_comparison import HeadComparison
from Navik_VLA.evaluation.benchmark.head_controls import HeadControls
from Navik_VLA.metrics.performance.speed_comparison import SpeedComparison
from Navik_VLA.core.config.sections.benchmark import DroidCompareConfig
from Navik_VLA.core.device import get_device
from Navik_VLA.evaluation.model_loader import load_model

PARTS = ("accuracy", "speed", "vita", "vita_speed", "controls")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Compare finished DROID runs.")
    parser.add_argument("--config", default="configs/droid/droid_compare.yaml")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    return parser.parse_args(argv)


def save(folder: Path, name: str, data: dict) -> None:
    """Write one part's results as JSON."""
    path = folder / f"{name}.json"
    path.write_text(json.dumps(data, indent=2))
    logger.info("saved {}", path)


def main(argv: list[str] | None = None) -> None:
    """Run the requested parts."""
    args = parse_args(argv)
    config = validate_config(load_yaml_tree(args.config), DroidCompareConfig)
    folder = Path(config.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device(get_device(config.score_device))
    baseline = config.runs[0]
    _, model_config = load_model(baseline.checkpoint, torch.device("cpu"))
    episode = DroidEpisode(baseline.run_config, config.data_root, model_config.img_size)
    logger.info("{} moments from {}", len(episode), config.data_root)

    if "accuracy" in args.parts:
        scorer = EpisodeScorer(episode, device, noise_seeds=config.noise_seeds)
        results = {}
        for run in config.runs:
            logger.info("scoring {}", run.name)
            model, _ = load_model(run.checkpoint, device)
            results[run.name] = scorer.score(model, config.action_steps, config.frame_steps)
        save(folder, "accuracy", results)

    if "speed" in args.parts:
        comparison = SpeedComparison(config, episode)
        resolved_devices = list(dict.fromkeys(get_device(d) for d in config.devices))
        save(
            folder,
            "speed",
            {d: comparison.measure(torch.device(d)) for d in resolved_devices},
        )

    if "vita" in args.parts:
        model, _ = load_model(baseline.checkpoint, device)
        save(folder, "vita", HeadComparison(config, episode).accuracy(model, device, folder))

    if "vita_speed" in args.parts:
        comparison = HeadComparison(config, episode)
        model, _ = load_model(baseline.checkpoint, device)
        head = comparison.load_head(model, device, folder)
        timings = {}
        for name in dict.fromkeys(get_device(d) for d in config.devices):
            timings[name] = comparison.speed(model, head, torch.device(name))
        save(folder, "vita_speed", timings)

    if "controls" in args.parts:
        model, _ = load_model(baseline.checkpoint, device)
        save(folder, "controls", HeadControls(config, episode).run(model, device))


if __name__ == "__main__":
    main()
