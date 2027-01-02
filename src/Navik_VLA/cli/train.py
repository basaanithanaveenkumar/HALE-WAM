"""``hale-wam-train``: train Navik-VLA, with DistributedDataParallel on every GPU by default."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from hale_core.config.load import load_yaml_tree
from loguru import logger

from Navik_VLA.training.ddp_launcher import DDPLauncher
from Navik_VLA.training.lean_trainer import train_lean
from Navik_VLA.training.train_arg_parser import parse_args


def _is_vlm_rl_config(config_path: str | None) -> bool:
    if not config_path or not Path(config_path).is_file():
        return False
    raw = load_yaml_tree(config_path)
    return raw.get("algorithm") in {"ppo", "grpo"} and "trunk" in raw and "judge" in raw


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()
    if _is_vlm_rl_config(known.config):
        from Navik_VLA.cli.vlm_ppo import main as vlm_ppo_main

        logger.info("Detected VLM-RL config {}; dispatching to `hale-wam-vlm-ppo all`", known.config)
        vlm_ppo_main(["all", "--config", known.config])
        return

    args = parse_args()
    DDPLauncher(args).run(train_lean)


if __name__ == "__main__":
    main()
