"""``hale-wam-step-compare``: flow matching against MeanFlow on a checkpoint's frames, by ODE steps."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Halo_VLA.dataloader.droid_dataset import build_droid_dataloader
from Halo_VLA.device import get_device
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.inference import load_model
from Halo_VLA.visualization.meanflow.meanflow_film import MeanFlowFilm
from Halo_VLA.visualization.showcase.film_writer import FilmWriter
from Halo_VLA.visualization.stepcompare.step_sweep_collector import StepSweepCollector
from Halo_VLA.visualization.stepcompare.sweep_scene import SweepScene


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Flow matching against MeanFlow, by number of ODE steps.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--droid_data_root", required=True)
    parser.add_argument("--output", default="outputs/showcase/step_compare", help="path without suffix")
    parser.add_argument("--steps", default="1,2,4,8,16,32", help="comma-separated step counts to compare")
    parser.add_argument("--reference_steps", type=int, default=64, help="flow-matching steps of the converged reference")
    parser.add_argument("--moments", type=int, default=3, help="moments spread over the episode")
    parser.add_argument("--history", type=int, default=3, help="observed frames, as trained")
    parser.add_argument("--stride", type=int, default=5, help="frames between them, as trained")
    parser.add_argument("--pace", type=float, default=1.0, help="above 1 is slower")
    parser.add_argument("--webp", action="store_true", help="also write a full-size lossless animated WebP")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def parse_steps(text: str, reference_steps: int) -> tuple[int, ...]:
    """``"1,2,4"`` -> ``(1, 2, 4)``, checked.

    Raises:
        HaloVLAConfigError: for a malformed list, or step counts that reach the reference's.
    """
    try:
        steps = tuple(sorted({int(part) for part in text.split(",")}))
    except ValueError as error:
        raise HaloVLAConfigError(f"--steps must be integers like 1,2,4,8; got {text!r}") from error
    if not steps or steps[0] < 1 or steps[-1] >= reference_steps:
        raise HaloVLAConfigError(f"--steps must be positive and below --reference_steps ({reference_steps})")
    return steps


def main(argv: list[str] | None = None) -> None:
    """Sample the same frames both ways and write the comparison."""
    args = parse_args(argv)
    steps = parse_steps(args.steps, args.reference_steps)
    device = torch.device(args.device) if args.device else get_device()
    model, config = load_model(args.checkpoint, device)
    if model.meanflow_visual_predictor is None:
        raise HaloVLAConfigError("this checkpoint has no frame predictor (world model disabled)")
    loader = build_droid_dataloader(
        args.droid_data_root, batch_size=1, img_size=config.img_size, action_dim=config.action_dim,
        state_dim=config.state_dim, num_sample_frames=args.history, frame_stride=args.stride,
        num_predict_frames=config.num_visual_predict_frames, action_horizon=config.action_chunk_size,
        max_samples=1, shuffle=False,
    )
    dataset = loader.dataset
    collector = StepSweepCollector(model, dataset.tokenizer, device, steps, args.reference_steps, args.seed)
    note = (f"checkpoint {Path(args.checkpoint).stem}; PSNR is against flow matching with {args.reference_steps} steps, "
            "so it favours flow matching at high step counts")
    picks = np.unique(np.linspace(0, len(dataset) - 1, args.moments).round().astype(int)).tolist()
    scenes = []
    for number, index in enumerate(picks, 1):
        logger.info("moment {}/{} (sample {})", number, len(picks), index)
        sweep = collector.collect(loader.collate_fn([dataset[index]]))
        scenes.append(SweepScene(sweep, note))
        output = Path(f"{args.output}_{number}")
        output.parent.mkdir(parents=True, exist_ok=True)
        scenes[-1].draw(len(steps), True).image().save(output.with_suffix(".png"))
    seconds = FilmWriter(webp=args.webp).save(MeanFlowFilm(scenes, args.pace).frames(), Path(args.output))
    logger.info("saved {}.gif, .mp4 and one .png per moment ({:.0f} s)", args.output, seconds)


if __name__ == "__main__":
    main()
