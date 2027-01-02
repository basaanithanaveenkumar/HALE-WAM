"""``hale-wam-consistency-dry-run``: the depth-action consistency term on recorded data, per camera.

    hale-wam-consistency-dry-run --data outputs/data/aloha_bimanual_replay --episodes 0:2

Run it before training with the term: ``realized`` must be near zero (otherwise a convention is
wrong); ``commanded`` is the commanded-versus-realized gap that the tolerance has to cover.
"""

from __future__ import annotations

import argparse
import json

from loguru import logger

from Navik_VLA.nn.models.consistency.consistency_dry_run import ConsistencyDryRun


def main(argv: list[str] | None = None) -> None:
    """Print the mean absolute residual per camera and motion source."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", required=True, help="a dataset written by hale-wam-sim-replay")
    p.add_argument("--episodes", default="0:2", help="start:stop")
    p.add_argument("--frame_stride", type=int, default=5)
    p.add_argument("--every", type=int, default=10, help="use every n-th moment")
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)
    start, stop = map(int, args.episodes.split(":"))
    results = ConsistencyDryRun(args.data, args.frame_stride).run(
        list(range(start, stop)), args.every
    )
    for camera, row in results.items():
        logger.success(
            "{:<42} {:<7} realized {:.2f} cm   commanded {:.2f} cm   commanded - gravity {:.2f} cm",
            camera,
            row["mount"],
            row["realized"],
            row["commanded"],
            row["commanded_minus_gravity"],
        )
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
