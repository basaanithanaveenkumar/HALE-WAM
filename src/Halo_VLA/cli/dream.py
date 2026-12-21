"""``hale-wam-dream``: give a text, get its dreamed continuation as words and as pictures."""

from __future__ import annotations

import argparse

from loguru import logger
from PIL import Image

from Halo_VLA.core.device import get_device
from Halo_VLA.evaluation.language_dreamer import LanguageDreamer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Dream the continuation of a text (checkpoint from --dataset language)")
    p.add_argument("--checkpoint", required=True, help="training checkpoint .pt")
    p.add_argument("--text", required=True, help="the text to continue")
    p.add_argument("--output", default="dream.png", help="where to save the dreamed pictures, side by side")
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--device", default="auto", type=get_device, help="auto | cpu | cuda | mps")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    dreamer = LanguageDreamer(args.checkpoint, args.device)
    dream = dreamer.dream(args.text, max_new_tokens=args.max_new_tokens)

    # The pictures go side by side into one image file.
    width, height = dream.frames[0].size
    strip = Image.new("RGB", (width * len(dream.frames), height))
    for number, frame in enumerate(dream.frames):
        strip.paste(frame, (number * width, 0))
    strip.save(args.output)

    # The words are the command's output, so they go to stdout.
    print(f"Dreamed words : {dream.text}")
    logger.info("saved {} dreamed pictures to {}", len(dream.frames), args.output)


if __name__ == "__main__":
    main()
