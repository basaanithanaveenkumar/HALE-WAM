"""Periodic training animations: the architecture film of a few samples of the current batch."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger

from Navik_VLA.visualization.showcase.architecture_film import ArchitectureFilm
from Navik_VLA.visualization.showcase.decoder_info import DecoderInfo
from Navik_VLA.visualization.showcase.episode import Episode
from Navik_VLA.visualization.showcase.film_writer import FilmWriter
from Navik_VLA.visualization.showcase.prediction_collector import PredictionCollector
from Navik_VLA.visualization.showcase.quadrant_film import BatchQuadrantFilm

#: output width, smaller than for sharing because training writes many GIFs
GIF_WIDTH = 1100


@torch.no_grad()
def generate_training_visualization(
    model,
    batch: dict,
    tokenizer,
    device: torch.device,
    output_dir: Path,
    global_step: int,
    epoch: int,
    max_videos: int = 4,
    pace: float = 1.0,
    diffusion_steps: int | None = None,
    generate_text: bool = True,
    architecture_film: bool = False,
    dataset: str = "",
) -> None:
    """Write up to ``max_videos`` 4-quadrant training GIFs (and optional architecture film) under ``output_dir``.

    Samples that ask for an action come first. A sample that fails is logged and skipped, so
    training goes on.

    Args:
        model: the network being trained.
        batch: the current collated batch.
        tokenizer: the dataset's tokenizer.
        device: where the model lives.
        output_dir: the run's directory.
        global_step: optimizer steps so far.
        epoch: the running epoch.
        max_videos: most samples to draw.
        pace: multiplies every duration; above 1 is slower.
        diffusion_steps: MeanFlow steps; the model's own setting when ``None``.
        generate_text: let the model write its caption (autoregressive, slow on MPS); off skips it.
        dataset: dataset name shown in the animation header.
    """
    collector = PredictionCollector(model, tokenizer, device, generate_text=generate_text)
    folder = Path(output_dir) / f"vis_epoch{epoch}_step{global_step}"
    footnote = f"training sample  ·  step {global_step:,}"

    # 1. Samples with an observed image, those with an action first.
    observed = batch["image_mask"].sum(dim=1)
    has_action = batch["action_mask"].sum(dim=1) > 0
    order = sorted(range(len(observed)), key=lambda b: not bool(has_action[b]))
    chosen = [b for b in order if observed[b] > 0][:max_videos]

    was_training = model.training
    model.eval()
    written = 0
    try:
        for index in chosen:
            try:
                # 2. Predict once, then draw the film of that moment.
                moment = collector.collect(batch, index, footnote, diffusion_steps)
                qfilm = BatchQuadrantFilm(moment, pace, dataset=dataset)
                FilmWriter(GIF_WIDTH, video=False).save(
                    qfilm.frames(), folder / f"sample_{index}_step{global_step}_quadrant"
                )
                if architecture_film:
                    film = ArchitectureFilm(Episode([moment], decoder=DecoderInfo.from_config(model.config)), pace)
                    FilmWriter(GIF_WIDTH, video=False).save(film.frames(), folder / f"sample_{index}_step{global_step}")
                written += 1
            except Exception:  # a picture is never worth a training run
                logger.exception("visualization of sample {} failed", index)
    finally:
        model.train(was_training)
    logger.info("saved {} visualization GIFs -> {}", written, folder)
