"""``hale-wam-showcase``: the architecture animation of a checkpoint's predictions, as GIF and MP4."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from Navik_VLA.data.datasets.droid_dataset import build_droid_dataloader
from Navik_VLA.data.datasets.eo_dataset import build_eo_dataloader
from Navik_VLA.core.device import resolve_device
from Navik_VLA.core.exceptions import NavikVLAConfigError
from Navik_VLA.evaluation import load_model
from Navik_VLA.visualization.showcase.architecture_episode_builder import ArchitectureEpisodeBuilder
from Navik_VLA.visualization.showcase.architecture_film import ArchitectureFilm
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.film_writer import FilmWriter
from Navik_VLA.visualization.showcase.prediction_collector import PredictionCollector


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Animate a HALE-WAM checkpoint or config architecture.")
    parser.add_argument("--checkpoint", default=None, help="trained NavikVLM checkpoint (.pt)")
    parser.add_argument("--config", default=None, help="architecture YAML config for walkthrough mode (configs/*.yaml)")
    parser.add_argument("--model_option", action="append", default=[], metavar="KEY=VALUE",
                        help="optional NavikVLMConfig overrides alongside --config")
    parser.add_argument("--output", default="outputs/showcase/architecture", help="path without suffix")
    parser.add_argument("--dataset", choices=("eo", "droid", "sim"), default="eo")
    parser.add_argument("--droid_data_root", default=None)
    parser.add_argument("--history", type=int, default=3, help="DROID/sim: observed frames, as trained")
    parser.add_argument("--stride", type=int, default=5, help="DROID/sim: frames between them, as trained")
    parser.add_argument("--moments", type=int, default=6, help="DROID/sim: moments spread over the episode; EO: questions")
    parser.add_argument("--subset", default="interleave-temporal", help="EO subset")
    parser.add_argument("--max_samples", type=int, default=1, help="dataset samples to search")
    parser.add_argument("--steps", type=int, default=None, help="MeanFlow steps (default: the checkpoint's)")
    parser.add_argument("--pace", type=float, default=1.0, help="above 1 is slower")
    parser.add_argument("--note", default=None, help="provenance line on every frame")
    parser.add_argument("--webp", action="store_true", help="also write a full-size animated WebP")
    parser.add_argument("--webp_quality", type=int, default=100, help="100 for lossless WebP, 90-95 for compact web assets")
    parser.add_argument("--gif_width", type=int, default=1380, help="GIF output width")
    parser.add_argument("--no_video", action="store_true", help="skip .mp4 writing")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if not args.checkpoint and not args.config:
        parser.error("pass either --checkpoint <pt> or --config <yaml>")
    return args


def _droid_episode(args, model, config, device, note: str) -> Episode:
    """Moments spread evenly over the first DROID episode."""
    if not args.droid_data_root:
        raise NavikVLAConfigError("--droid_data_root is required with --dataset droid")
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
        raise NavikVLAConfigError("the dataset has no sample to show; raise --max_samples")
    return Episode(moments, aspect=4 / 3, decoder=DecoderInfo.from_config(config))


def main(argv: list[str] | None = None) -> None:
    """Load a checkpoint or YAML config, build an episode, and write the architecture animation."""
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.config and not args.checkpoint:
        episode = ArchitectureEpisodeBuilder.from_yaml(
            args.config,
            model_options=args.model_option,
            history=args.history,
            stride=args.stride,
            moments=args.moments,
            seed=args.seed,
        ).build()
        if args.note:
            episode = Episode(
                [type(m)(**{**m.__dict__, "footnote": args.note}) for m in episode.moments],
                history_seconds=episode.history_seconds,
                future_seconds=episode.future_seconds,
                duration=episode.duration,
                aspect=episode.aspect,
                decoder=episode.decoder,
                state_low=episode.state_low,
                state_high=episode.state_high,
            )
    else:
        device = resolve_device(args.device)
        model, config = load_model(args.checkpoint, device)
        note = args.note or f"checkpoint {Path(args.checkpoint).stem}"
        build = _droid_episode if args.dataset == "droid" else _eo_episode
        episode = build(args, model, config, device, note)
    seconds = FilmWriter(
        gif_width=args.gif_width, video=not args.no_video, webp=args.webp, webp_quality=args.webp_quality
    ).save(ArchitectureFilm(episode, args.pace).frames(), Path(args.output))
    logger.info("saved {}.gif{} ({:.0f} s)", args.output, " and .webp" if args.webp else "", seconds)


if __name__ == "__main__":
    main()
