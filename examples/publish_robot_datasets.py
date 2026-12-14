"""Extract tar / LeRobot robot datasets and push separate public HF streaming datasets per robot.

Usage:
    python examples/publish_robot_datasets.py              # build locally in /tmp/hale_wam_streaming
    python examples/publish_robot_datasets.py --push       # build and upload separate repos per robot
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from loguru import logger

from Halo_VLA.data_gen.streaming_builder import RobotStreamingBuilder

SOURCE_REPO = "naveenkumarbasaanitha/hale-wam-data"

ROBOT_SPECS: dict[str, dict[str, str]] = {
    "aloha": {
        "subdir": "aloha_bimanual",
        "repo_id": "naveenkumarbasaanitha/hale-wam-aloha",
        "title": "HALE-WAM ALOHA Bimanual Streaming Dataset",
        "desc": "140 scripted + bimanual manipulation episodes for the ALOHA robot (14-DoF), partitioned into pretrain, midtrain, and finetune streaming Parquet splits.",
    },
    "g1": {
        "subdir": "g1_humanoid",
        "repo_id": "naveenkumarbasaanitha/hale-wam-g1",
        "title": "HALE-WAM Unitree G1 Streaming Dataset",
        "desc": "90 humanoid bimanual manipulation episodes for the Unitree G1 robot (29-DoF), partitioned into pretrain, midtrain, and finetune streaming Parquet splits.",
    },
    "droid": {
        "subdir": "droid_one_episode",
        "repo_id": "naveenkumarbasaanitha/hale-wam-droid",
        "title": "HALE-WAM DROID Streaming Dataset",
        "desc": "Franka DROID demonstration episodes partitioned into pretrain, midtrain, and finetune streaming Parquet splits.",
    },
}


def write_card(out_dir: Path, spec: dict[str, str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    card = f"""---
license: mit
task_categories:
- robotics
tags:
- hale-wam
- vla
- streaming
- robotics
configs:
- config_name: default
  data_files:
  - split: pretrain
    path: "data/pretrain-*.parquet"
  - split: midtrain
    path: "data/midtrain-*.parquet"
  - split: finetune
    path: "data/finetune-*.parquet"
---

# {spec['title']}

{spec['desc']}

## Stream directly

```python
from datasets import load_dataset

for stage in ("pretrain", "midtrain", "finetune"):
    ds = load_dataset("{spec['repo_id']}", split=stage, streaming=True)
    row = next(iter(ds))
    print(stage, row["episode_index"], row["task"], len(row["action"]))
```
"""
    readme = out_dir / "README.md"
    readme.write_text(card)
    return readme


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/hale_wam_streaming"))
    parser.add_argument("--tar-dir", type=Path, default=None, help="Optional folder with .tar archives")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--card-only", action="store_true", help="Only update README.md on the Hub")
    parser.add_argument("--robots", nargs="+", default=list(ROBOT_SPECS.keys()))
    args = parser.parse_args()

    api = HfApi() if (args.push or args.card_only) else None
    if args.card_only:
        for robot in args.robots:
            spec = ROBOT_SPECS[robot]
            out_dir = args.work_dir / f"hale-wam-{robot}"
            readme = write_card(out_dir, spec)
            api.create_repo(spec["repo_id"], repo_type="dataset", exist_ok=True, private=False)
            api.upload_file(
                path_or_fileobj=str(readme),
                path_in_repo="README.md",
                repo_id=spec["repo_id"],
                repo_type="dataset",
                commit_message=f"Update dataset card splits config for {robot}",
            )
            logger.info("updated card for {}", spec["repo_id"])
        return

    raw_dir = args.work_dir / "raw"
    if args.tar_dir:
        RobotStreamingBuilder.extract_tar_archives(args.tar_dir, raw_dir)

    allow = [f"{ROBOT_SPECS[r]['subdir']}/**" for r in args.robots]
    logger.info("downloading {} ({}) to {}", SOURCE_REPO, allow, raw_dir)
    snapshot_download(
        repo_id=SOURCE_REPO,
        repo_type="dataset",
        local_dir=str(raw_dir),
        allow_patterns=allow,
    )

    for robot in args.robots:
        spec = ROBOT_SPECS[robot]
        lerobot_root = raw_dir / spec["subdir"]
        out_dir = args.work_dir / f"hale-wam-{robot}"
        builder = RobotStreamingBuilder(robot=robot)
        builder.build_splits(lerobot_root, out_dir)
        write_card(out_dir, spec)
        if api is not None:
            api.create_repo(spec["repo_id"], repo_type="dataset", exist_ok=True, private=False)
            api.upload_folder(
                repo_id=spec["repo_id"],
                repo_type="dataset",
                folder_path=str(out_dir),
                commit_message=f"Publish {robot} streaming pretrain/midtrain/finetune Parquet splits",
            )
            logger.info("uploaded {}", spec["repo_id"])


if __name__ == "__main__":
    main()
