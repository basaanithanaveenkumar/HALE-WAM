"""``hale-wam-geometry-study``: does predicting depth and normals help the RGB frames, and how well does it do them?

Every checkpoint is sampled with the same MeanFlow steps from the same noise on the same moments of
the episode, so the lines differ only in the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Navik_VLA.cli.step_compare import parse_steps
from Navik_VLA.data.datasets.droid_dataset import build_droid_dataloader
from Navik_VLA.core.device import resolve_device
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.nn.models.visual_prediction.world_model_targets import WorldModelTargets
from Navik_VLA.evaluation import load_model
from Navik_VLA.visualization.geometrystudy import GeometryScorer
from Navik_VLA.visualization.showcase.image_conversion import to_rgb
from Navik_VLA.visualization.stepcompare.frame_step_sampler import FrameStepSampler
from Navik_VLA.visualization.stepcompare.image_metrics import ImageMetrics
from Navik_VLA.visualization.stepstudy.model_conditioner import ModelConditioner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="RGB, depth and normal quality of world-model checkpoints.")
    parser.add_argument("--baseline_ckpt", required=True, help="RGB-only MeanFlow checkpoint")
    parser.add_argument("--geometry_ckpts", nargs="+", required=True, help="geometry checkpoints, any order")
    parser.add_argument("--droid_data_root", required=True)
    parser.add_argument("--geometry_cache_dir", required=True)
    parser.add_argument("--geometry_teacher", default="da3", choices=("da3", "moge2"),
                        help="the teacher whose labels the checkpoints were trained on")
    parser.add_argument("--output", default="outputs/showcase/geometry_study.json")
    parser.add_argument("--steps", default="4", help="MeanFlow steps to sample with")
    parser.add_argument("--moments", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Score the baseline and every geometry checkpoint, print a table and save the numbers."""
    args = parse_args(argv)
    steps = parse_steps(args.steps, 1 + 10**6)[0]
    device = resolve_device(args.device)
    base_model, base_config = load_model(args.baseline_ckpt, device)
    loader = build_droid_dataloader(
        args.droid_data_root, batch_size=1, img_size=base_config.img_size, action_dim=base_config.action_dim,
        state_dim=base_config.state_dim, num_sample_frames=args.history, frame_stride=args.stride,
        num_predict_frames=base_config.num_visual_predict_frames, action_horizon=base_config.action_chunk_size,
        max_samples=1, shuffle=False, geometry_cache_dir=args.geometry_cache_dir,
        geometry_teacher=args.geometry_teacher,
    )
    dataset = loader.dataset
    picks = np.unique(np.linspace(0, len(dataset) - 1, args.moments).round().astype(int)).tolist()
    batches = [loader.collate_fn([dataset[i]]) for i in picks]

    rows = [("baseline (RGB only)", args.baseline_ckpt, base_model, base_config)]
    for path in args.geometry_ckpts:
        model, config = load_model(path, device)
        if not WorldModelTargets(config.world_model_targets).geometry:
            raise NavikVLAConfigError(f"{path} was not trained with geometry targets")
        rows.append((f"geometry {Path(path).stem}", path, model, config))
    rows[1:] = sorted(rows[1:], key=lambda row: int(row[1].rsplit("epoch", 1)[1].split(".")[0]))

    results = []
    for label, path, model, config in rows:
        conditioner = ModelConditioner(model, dataset.tokenizer, device)
        psnr, depth_err, normal_err = [], [], []
        for m, batch in enumerate(batches):
            velocity = conditioner.velocity_for(batch)
            truth = [to_rgb(batch["future_frames"][0, f]) for f in range(batch["future_frames"].shape[1])]
            targets = WorldModelTargets(config.world_model_targets)
            channels = targets.channels
            for k in range(args.seeds):
                generator = torch.Generator().manual_seed(1000 * k + m)  # same noise for every model
                frames = batch["future_frames"][0].shape[0]
                noise = torch.randn(frames, channels, *batch["future_frames"].shape[-2:], generator=generator).to(device)
                sample = FrameStepSampler.mean_flow(velocity, noise, steps)  # [F, C, H, W]
                for f in range(frames):
                    if targets.has_rgb:
                        psnr.append(ImageMetrics.psnr(to_rgb(sample[f, :3]), truth[f]))
                    if targets.geometry:
                        d, n = GeometryScorer.score(
                            sample[f].cpu(), batch["future_geometry"][0, f], batch["future_valid"][0, f], targets)
                        depth_err.append(d)
                        normal_err.append(n)
        results.append({
            "label": label, "checkpoint": path,
            "psnr_db": float(np.mean(psnr)) if psnr else None,
            "psnr_sem": float(np.std(psnr) / np.sqrt(len(psnr))) if psnr else None,
            "depth_abs_rel": float(np.nanmean(depth_err)) if depth_err else None,
            "normal_deg": float(np.nanmean(normal_err)) if normal_err else None,
            "samples": len(batches) * args.seeds * batches[0]["future_frames"].shape[1],
        })
        logger.info("{}", results[-1])

    logger.info("{:<28}{:>12}{:>14}{:>12}", "model", "RGB PSNR dB", "depth absrel", "normal deg")
    for r in results:
        depth = "-" if r["depth_abs_rel"] is None else f"{r['depth_abs_rel']:.3f}"
        normal = "-" if r["normal_deg"] is None else f"{r['normal_deg']:.1f}"
        psnr = "-" if r["psnr_db"] is None else f"{r['psnr_db']:.2f} ±{r['psnr_sem']:.2f}"
        logger.info("{:<28}{:>12}{:>14}{:>12}", r["label"], psnr, depth, normal)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"steps": steps, "moments": len(batches), "seeds": args.seeds, "rows": results}, indent=2))
    logger.info("saved {}", output)


if __name__ == "__main__":
    main()
