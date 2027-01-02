"""``hale-wam-action-tokens``: ground-truth RT-2-style action tokens for LeRobot datasets.

hale-wam-action-tokens --data_root outputs/data/aloha_bimanual outputs/data/g1_humanoid
"""

from __future__ import annotations

import argparse

from loguru import logger

from Navik_VLA.data.action_tokens import ActionTokenPipeline


def main(argv: list[str] | None = None) -> None:
    """Tokenise every dataset given and print its round-trip error table."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data_root", nargs="+", required=True, help="one or more LeRobot datasets")
    p.add_argument("--bins", type=int, default=256, help="tokens per action value")
    p.add_argument("--low_quantile", type=float, default=0.01)
    p.add_argument("--high_quantile", type=float, default=0.99)
    args = p.parse_args(argv)
    for root in args.data_root:
        report = ActionTokenPipeline(root, args.bins, args.low_quantile, args.high_quantile).run()
        logger.success(
            "{}: {} episodes, {} frames\n{}", root, report.episodes, report.frames, report.table()
        )


if __name__ == "__main__":
    main()
