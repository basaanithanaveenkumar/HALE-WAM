"""``hale-wam-train``: train Halo-VLA, with DistributedDataParallel on every GPU by default."""

from __future__ import annotations

from Halo_VLA.training.ddp_launcher import DDPLauncher
from Halo_VLA.training.lean_trainer import train_lean
from Halo_VLA.training.train_arg_parser import parse_args


def main() -> None:
    args = parse_args()
    DDPLauncher(args).run(train_lean)


if __name__ == "__main__":
    main()
