"""``hale-wam-publish``: publish streaming datasets or multi-stage checkpoints to HF Hub."""

from __future__ import annotations

import argparse
import threading
from pathlib import Path

from loguru import logger

from Navik_VLA.hub.checkpoint_publisher import CheckpointPublisher
from Navik_VLA.hub.dataset_publisher import ROBOT_SPECS, DatasetPublisher
from Navik_VLA.hub.navik_sync_config import DEFAULT_NAVIK_REPO_ID, NavikSyncConfig
from Navik_VLA.hub.navik_sync_worker import NavikSyncWorker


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

    navik = sub.add_parser("navik-sync", help="Continuously sync outputs/runs to the NAVIK HF repo.")
    navik.add_argument("--watch", action="append", default=None, help="Directory to watch (repeatable).")
    navik.add_argument("--repo-id", default=DEFAULT_NAVIK_REPO_ID)
    navik.add_argument("--interval-hours", type=float, default=2.0)
    navik.add_argument("--private", action="store_true", default=False)
    navik.add_argument("--once", action="store_true", default=False)
    return parser.parse_args(argv)


def _run_navik_sync(args: argparse.Namespace) -> None:
    """Run one-shot or periodic NAVIK artifact sync from CLI options."""
    watch_dirs = args.watch if args.watch else ["outputs", "runs"]  # default watched trees
    cfg = NavikSyncConfig.from_mapping(
        {
            "repo_id": args.repo_id,
            "private": args.private,
            "interval_hours": args.interval_hours,
            "enabled": True,
            "sync_on_exit": True,
        }
    )
    worker = NavikSyncWorker(cfg, watch_dirs=watch_dirs)  # incremental uploader
    if args.once:
        result = worker.sync_once()  # single foreground pass
        logger.info("NAVIK one-shot sync finished: {}", result)
        return
    stop_event = threading.Event()  # graceful Ctrl-C signal
    logger.info("Starting NAVIK sync loop (repo={}, watch={})", cfg.repo_id, watch_dirs)
    try:
        worker.sync_once()  # initial snapshot
        while not stop_event.wait(timeout=cfg.interval_seconds):
            worker.sync_once()  # periodic upload
    except KeyboardInterrupt:
        logger.info("NAVIK sync interrupted; performing final flush.")
        worker.sync_once()  # final flush on exit


def main(argv: list[str] | None = None) -> None:
    """Dispatch dataset, checkpoint, or NAVIK sync Hub upload."""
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
    if args.target == "navik-sync":
        _run_navik_sync(args)
        return
    card = f"---\nlicense: mit\ntags:\n- hale-wam\n- vla\n- robotics\n---\n\n# {args.repo_id}\n\nMulti-stage HALE-WAM TPVFormer checkpoints and YAML configs.\n"
    CheckpointPublisher(args.repo_id).publish_stages(
        {"pretrain": args.pretrain_dir, "midtrain": args.midtrain_dir, "posttrain": args.posttrain_dir},
        args.staging_dir,
        card,
    )


if __name__ == "__main__":
    main()
