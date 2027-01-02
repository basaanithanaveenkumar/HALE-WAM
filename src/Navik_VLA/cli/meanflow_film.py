"""``hale-wam-meanflow-film``: an animation that explains MeanFlow, as GIF and MP4."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from loguru import logger

from Navik_VLA.visualization.meanflow.frame_scene import FrameScene
from Navik_VLA.visualization.meanflow.idea_scene import IdeaScene
from Navik_VLA.visualization.meanflow.meanflow_film import MeanFlowFilm
from Navik_VLA.visualization.meanflow.race_scene import RaceScene
from Navik_VLA.visualization.meanflow.recipe_scene import RecipeScene
from Navik_VLA.visualization.meanflow.ring_of_blobs import RingOfBlobs
from Navik_VLA.visualization.meanflow.toy_flows import ToyFlows
from Navik_VLA.visualization.showcase.film_writer import FilmWriter


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description="Animate how MeanFlow works.")
    parser.add_argument("--output", default="outputs/showcase/meanflow", help="path without suffix")
    parser.add_argument("--frames", default=None,
                        help=".npz with 'paths' [F, N+1, H, W, 3] and 'recorded' [F, H, W, 3] from a checkpoint")
    parser.add_argument("--frames_note", default="sampling paths of a HALE-WAM checkpoint")
    parser.add_argument("--iterations", type=int, default=12000, help="training steps of each toy model")
    parser.add_argument("--pace", type=float, default=1.0, help="above 1 is slower")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Train the toy models and write the film."""
    args = parse_args(argv)
    flows = ToyFlows(RingOfBlobs(), args.iterations, args.seed)
    race = RaceScene(flows)
    for steps, flow_matching, mean_flow in race.scores:
        logger.info("{:>3d} calls: on target  flow matching {:.1%}  MeanFlow {:.1%}", steps, flow_matching, mean_flow)
    scenes = [IdeaScene(flows), race, RecipeScene()]
    if args.frames:
        saved = np.load(args.frames)
        scenes.append(FrameScene(saved["paths"], saved["recorded"], args.frames_note))
    seconds = FilmWriter().save(MeanFlowFilm(scenes, args.pace).frames(), Path(args.output))
    logger.info("saved {}.gif and .mp4 ({:.0f} s)", args.output, seconds)


if __name__ == "__main__":
    main()
