"""``hale-wam-step-study``: a flow-matching model against a MeanFlow model, by number of ODE steps."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Halo_VLA.cli.step_compare import parse_steps
from Halo_VLA.dataloader.droid_dataset import build_droid_dataloader
from Halo_VLA.device import get_device
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.inference import load_model
from Halo_VLA.visualization.stepstudy.model_conditioner import ModelConditioner
from Halo_VLA.visualization.stepstudy.step_study_runner import StepStudyRunner
from Halo_VLA.visualization.stepstudy.study_arm import StudyArm
from Halo_VLA.visualization.stepstudy.study_chart import StudyChart


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Flow-matching model against MeanFlow model, by ODE steps.")
    parser.add_argument("--flow_matching_ckpt", required=True, help="model trained with meanflow_ratio 0")
    parser.add_argument("--mean_flow_ckpt", required=True, help="model trained with meanflow_ratio > 0")
    parser.add_argument("--droid_data_root", required=True)
    parser.add_argument("--output", default="outputs/showcase/step_study", help="path without suffix")
    parser.add_argument("--steps", default="1,2,4,8,16,32")
    parser.add_argument("--reference_steps", type=int, default=128, help="steps of each model's own converged sample")
    parser.add_argument("--moments", type=int, default=6, help="moments spread over the episode")
    parser.add_argument("--seeds", type=int, default=4, help="noise draws per moment")
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Sample both models at every step count and write the table, the figure and the raw numbers."""
    args = parse_args(argv)
    steps = parse_steps(args.steps, args.reference_steps)
    device = torch.device(args.device) if args.device else get_device()
    flow_model, flow_config = load_model(args.flow_matching_ckpt, device)
    mean_model, mean_config = load_model(args.mean_flow_ckpt, device)
    for name, model, config in (("flow matching", flow_model, flow_config), ("MeanFlow", mean_model, mean_config)):
        if model.meanflow_visual_predictor is None:
            raise HaloVLAConfigError(f"the {name} checkpoint has no frame predictor")
        logger.info("{} model trained with meanflow_ratio = {}", name, config.meanflow_ratio)
    loader = build_droid_dataloader(
        args.droid_data_root, batch_size=1, img_size=mean_config.img_size, action_dim=mean_config.action_dim,
        state_dim=mean_config.state_dim, num_sample_frames=args.history, frame_stride=args.stride,
        num_predict_frames=mean_config.num_visual_predict_frames, action_horizon=mean_config.action_chunk_size,
        max_samples=1, shuffle=False,
    )
    dataset = loader.dataset
    picks = np.unique(np.linspace(0, len(dataset) - 1, args.moments).round().astype(int)).tolist()
    batches = [loader.collate_fn([dataset[i]]) for i in picks]
    flow = ModelConditioner(flow_model, dataset.tokenizer, device)
    mean = ModelConditioner(mean_model, dataset.tokenizer, device)
    arms = [
        StudyArm("flow matching: trained r = t, Euler steps", "flow_matching", flow.velocity_for),
        StudyArm("MeanFlow: trained with intervals, MeanFlow steps", "mean_flow", mean.velocity_for),
        StudyArm("MeanFlow model, Euler steps", "flow_matching", mean.velocity_for),
    ]
    result = StepStudyRunner(arms, steps, args.seeds, args.reference_steps, device).run(batches)

    output = Path(args.output)
    result.save(output.with_suffix(".json"))
    StudyChart().save(result, output.with_suffix(".png"))
    for metric, title in (("truth", "PSNR against the recorded frame"), ("self", "PSNR against the model's own converged sample")):
        logger.info("{} (mean over {} moments; standard error in brackets)", title, len(batches))
        logger.info("{:<52}{}", "steps", "".join(f"{n:>13d}" for n in steps))
        for a, label in enumerate(result.labels):
            cells = "".join(f"{m:>7.2f} ({s:.2f})" for m, s in zip(result.mean(metric)[a], result.sem(metric)[a]))
            logger.info("{:<52}{}", label, cells)
    for a, label in enumerate(result.labels):
        logger.info("fewest steps within 0.5 dB of its own best (converged-sample metric): {} -> {}",
                    label, result.steps_within("self", a))
    logger.info("saved {}.png and .json", args.output)


if __name__ == "__main__":
    main()
