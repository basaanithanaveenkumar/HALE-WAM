"""``hale-wam-publish``: publish streaming datasets or multi-stage checkpoints to HF Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from Halo_VLA.hub.checkpoint_publisher import CheckpointPublisher
from Halo_VLA.hub.dataset_publisher import ROBOT_SPECS, DatasetPublisher


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="target", required=True)

    ds = sub.add_parser("datasets", help="Build and publish per-robot streaming datasets.")
    ds.add_argument("--work-dir", type=Path, default=Path("/tmp/hale_wam_streaming"))
    ds.add_argument("--tar-dir", type=Path, default=None)
    ds.add_argument("--robots", nargs="+", default=list(ROBOT_SPECS))
    ds.add_argument("--push", action="store_true")
    ds.add_argument("--card-only", action="store_true")

    ckpt = sub.add_parser("checkpoints", help="Publish stage checkpoints + configs to a model repo.")
    ckpt.add_argument("--repo-id", required=True)
    ckpt.add_argument("--pretrain-dir", type=Path, default=Path("outputs/stages/pretrain"))
    ckpt.add_argument("--midtrain-dir", type=Path, default=Path("outputs/stages/midtrain"))
    ckpt.add_argument("--posttrain-dir", type=Path, default=Path("outputs/stages/posttrain"))
    ckpt.add_argument("--staging-dir", type=Path, default=Path("/tmp/hale_wam_hf_stage"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch dataset or checkpoint Hub upload."""
    args = parse_args(argv)
    if args.target == "datasets":
        DatasetPublisher().publish(
            work_dir=args.work_dir,
            robots=args.robots,
            tar_dir=args.tar_dir,
            push=args.push,
            card_only=args.card_only,
        )
        return
    card = f"---\nlicense: mit\ntags:\n- hale-wam\n- vla\n- robotics\n---\n\n# {args.repo_id}\n\nMulti-stage HALE-WAM TPVFormer checkpoints and YAML configs.\n"
    CheckpointPublisher(args.repo_id).publish_stages(
        {"pretrain": args.pretrain_dir, "midtrain": args.midtrain_dir, "posttrain": args.posttrain_dir},
        args.staging_dir,
        card,
    )


if __name__ == "__main__":
    main()
