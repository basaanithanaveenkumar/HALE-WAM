"""``hale-wam-showcase``: the architecture animation of a checkpoint's predictions, as GIF and MP4."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Halo_VLA.dataloader.droid_dataset import build_droid_dataloader
from Halo_VLA.dataloader.eo_dataset import build_eo_dataloader
from Halo_VLA.device import get_device
from Halo_VLA.exceptions import HaloVLAConfigError
from Halo_VLA.inference import load_model
from Halo_VLA.visualization.showcase.architecture_film import ArchitectureFilm
from Halo_VLA.visualization.showcase.decoder_info import DecoderInfo
from Halo_VLA.visualization.showcase.film_writer import FilmWriter
from Halo_VLA.visualization.showcase.episode import Episode
from Halo_VLA.visualization.showcase.prediction_collector import PredictionCollector


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Animate a HALE-WAM checkpoint's predictions.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/showcase/architecture", help="path without suffix")
    parser.add_argument("--dataset", choices=("eo", "droid"), default="eo")
    parser.add_argument("--droid_data_root", default=None)
    parser.add_argument("--history", type=int, default=3, help="DROID: observed frames, as trained")
    parser.add_argument("--stride", type=int, default=5, help="DROID: frames between them, as trained")
    parser.add_argument("--moments", type=int, default=6, help="DROID: moments spread over the episode; EO: questions")
    parser.add_argument("--subset", default="interleave-temporal", help="EO subset")
    parser.add_argument("--max_samples", type=int, default=1, help="dataset samples to search")
    parser.add_argument("--steps", type=int, default=None, help="MeanFlow steps (default: the checkpoint's)")
    parser.add_argument("--pace", type=float, default=1.0, help="above 1 is slower")
    parser.add_argument("--note", default=None, help="provenance line on every frame")
    parser.add_argument("--webp", action="store_true", help="also write a full-size lossless animated WebP")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def _droid_episode(args, model, config, device, note: str) -> Episode:
    """Moments spread evenly over the first DROID episode."""
    if not args.droid_data_root:
        raise HaloVLAConfigError("--droid_data_root is required with --dataset droid")
    loader = build_droid_dataloader(
        args.droid_data_root, batch_size=1, img_size=config.img_size, action_dim=config.action_dim,
        state_dim=config.state_dim, num_sample_frames=args.history, frame_stride=args.stride,
        num_predict_frames=config.num_visual_predict_frames, action_horizon=config.action_chunk_size,
        max_samples=1, shuffle=False,
    )
    dataset = loader.dataset
    collector = PredictionCollector(model, dataset.tokenizer, device)
    fps = dataset.cfg.fps
    picks = np.unique(np.linspace(0, len(dataset) - 1, args.moments).round().astype(int))
    moments = []
    for index in picks.tolist():
        batch = loader.collate_fn([dataset[index]])
        seconds = dataset.moments[index][1] / fps
        logger.info("predicting the moment at {:.1f} s", seconds)
        moments.append(collector.collect(batch, 0, note, args.steps, seconds=seconds))
    episode = dataset.episodes[0]
    states = dataset._load_episode_parquet(episode["data_path"])[1]  # [T, S], for the range of every value
    task = episode["task"]
    # The prompt wraps the task in a template; the diagram shows the task itself.
    moments = [type(m)(**{**m.__dict__, "instruction": task}) for m in moments]
    return Episode(
        moments,
        history_seconds=(args.history - 1) * args.stride / fps,
        future_seconds=config.num_visual_predict_frames * args.stride / fps,
        duration=episode["length"] / fps,
        aspect=16 / 9,
        state_low=states.min(axis=0),
        state_high=states.max(axis=0),
        decoder=DecoderInfo.from_config(config),
    )


def _eo_episode(args, model, config, device, note: str) -> Episode:
    """Up to ``--moments`` EO questions, one moment each, in the dataset's order."""
    loader = build_eo_dataloader(
        subset=args.subset, num_predict_frames=config.num_visual_predict_frames, img_size=config.img_size,
        max_seq_len=256, num_workers=0, shuffle=False, max_samples=args.max_samples, batch_size=1,
        action_dim=config.action_dim, state_dim=config.state_dim, pin_memory=False,
    )
    collector = PredictionCollector(model, loader.dataset.tokenizer, device)
    moments = []
    for batch in loader:
        moments.append(collector.collect(batch, 0, note, args.steps))
        if len(moments) == args.moments:
            break
    if not moments:
        raise HaloVLAConfigError("the dataset has no sample to show; raise --max_samples")
    return Episode(moments, aspect=4 / 3, decoder=DecoderInfo.from_config(config))


def main(argv: list[str] | None = None) -> None:
    """Load the checkpoint, predict, and write the animation."""
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device) if args.device else get_device()
    model, config = load_model(args.checkpoint, device)
    note = args.note or f"checkpoint {Path(args.checkpoint).stem}"
    build = _droid_episode if args.dataset == "droid" else _eo_episode
    episode = build(args, model, config, device, note)
    seconds = FilmWriter(webp=args.webp).save(ArchitectureFilm(episode, args.pace).frames(), Path(args.output))
    logger.info("saved {}.gif, .mp4{} ({:.0f} s)", args.output, " and .webp" if args.webp else "", seconds)


if __name__ == "__main__":
    main()
