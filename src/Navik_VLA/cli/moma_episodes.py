"""``hale-wam-moma-episodes``: build ``episodes.jsonl`` for a MoMa clone."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from loguru import logger

from Navik_VLA.data.datasets.airoa_moma_dataset.episode_jsonl import build_jsonl


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate episodes.jsonl for AiroaMomaDataset")
    ap.add_argument("--data_root", default="/home/ha/datasets/airoa-moma",
                    help="Path to the local airoa-moma clone")
    ap.add_argument("--camera", default="head", choices=["head", "hand"],
                    help="Camera to use for video path generation")
    ap.add_argument("--out_path", default=None,
                    help="Output path for episodes.jsonl (default: <data_root>/episodes.jsonl)")
    ap.add_argument("--overwrite", action="store_true", default=True,
                    help="Overwrite existing episodes.jsonl")
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    data_root = Path(args.data_root).expanduser().resolve()
    if not data_root.is_dir():
        logger.error(f"data_root not found: {data_root}")
        sys.exit(1)

    out_path = Path(args.out_path) if args.out_path else data_root / "episodes.jsonl"

    n = build_jsonl(data_root, args.camera, out_path, overwrite=args.overwrite)
    if n == 0:
        logger.error("No episodes written - check your data_root and camera argument.")
        sys.exit(1)


if __name__ == "__main__":
    main()
