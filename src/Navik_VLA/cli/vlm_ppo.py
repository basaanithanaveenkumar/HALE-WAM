"""``hale-wam-vlm-ppo``: probe -> train -> visualize (direct RL without BC warm-start by default)."""

from __future__ import annotations

import argparse
import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from hale_core.config import load_registered_config
from loguru import logger

from Navik_VLA.core.exceptions import NavikVLAError
from Navik_VLA.rl.config import VlmPpoConfig
from Navik_VLA.rl.pipelines.vlm_ppo_pipeline import VlmPpoPipeline
from Navik_VLA.visualization.epoch_visualizer import EpochVisualizer
from Navik_VLA.visualization.vlm_ppo.fidelity_plot import FidelityPlot
from Navik_VLA.visualization.vlm_ppo.quadrant_film import QuadrantFilm
from Navik_VLA.visualization.vlm_ppo.reward_film import RewardFilm
from Navik_VLA.visualization.vlm_ppo.training_plot import TrainingPlot

STAGES = ("pretrain", "probe", "train", "visualize", "all")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="PPO on HALE-WAM with a vision-language reward.")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", default="configs/rl/vlm_ppo.yaml")
    parser.add_argument(
        "--all_plots",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Also render secondary reward_film.gif, training.png, and fidelity.png alongside quadrant.gif.",
    )
    return parser.parse_args(argv)


def run(stage: str, config: VlmPpoConfig, all_plots: bool = False) -> None:
    """Run one stage, or all of them in order."""
    from contextlib import nullcontext

    pipeline = VlmPpoPipeline(config)
    out = pipeline.output
    mon = pipeline.gpu_monitor
    if mon is not None:
        mon.start()
    try:
        if stage == "pretrain" or (stage == "all" and getattr(config, "bc_warm_start", False)):
            pipeline.pretrain()
        if stage in ("probe", "all"):
            pipeline.probe()
        if stage in ("train", "all"):
            pipeline.train()
            if stage == "all":
                pipeline.release_models()
        if stage in ("visualize", "all"):
            with (mon.phase("rl_visualize") if mon is not None else nullcontext()):
                written = [QuadrantFilm().render(out, out / "quadrant.gif")]
                written.extend(
                    EpochVisualizer().render_vlm_ppo_rollouts(
                        out,
                        config,
                        model_name=f"HALE-WAM {getattr(config, 'algorithm', 'ppo').upper()}",
                    )
                )
                if all_plots:
                    written.extend(
                        [
                            RewardFilm().render(out, out / "reward_film.gif"),
                            TrainingPlot().render({config.judge.name: out}, out / "training.png"),
                        ]
                    )
                    if (out / "fidelity.json").is_file():
                        written.append(FidelityPlot().render(out, out / "fidelity.png"))
            logger.info("wrote {}", ", ".join(map(str, written)))
    finally:
        if mon is not None:
            mon.stop()
            mon.save_json(out / "gpu_utilization.json")
            if stage in ("visualize", "probe") and stage != "all":
                mon.log_summary(logger_fn=logger, title=config.variant)


def main(argv: list[str] | None = None) -> None:
    """Load the config and run; expected errors exit with a message."""
    args = parse_args(argv)
    try:
        run(args.stage, load_registered_config(args.config, schema="vlm_ppo"), all_plots=args.all_plots)
    except (NavikVLAError, FileNotFoundError) as error:
        logger.error("{}", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
