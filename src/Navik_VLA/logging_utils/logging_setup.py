"""Central loguru setup for HALE-WAM entry points (Section 9.7)."""

from __future__ import annotations

import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loguru import logger

from Navik_VLA.logging_utils.intercept_handler import InterceptHandler
from Navik_VLA.logging_utils.logging_config import LoggingConfig, load_logging_config

_LOG_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | "
    "run={extra[run]} stage={extra[stage]} step={extra[step]} rank={extra[rank]} | "
    "{name}:{function}:{line} - {message}"
)


def configure_logging(
    log_dir: Path | str,
    config: LoggingConfig | None = None,
    *,
    rank: int = 0,
    run_name: str = "run",
    stage: str = "train",
) -> list[int]:
    """Configure loguru once for a run and intercept stdlib ``logging``.

    Rank 0 writes to the console and ``<log_dir>/train.log``.
    Non-zero ranks write warnings and errors to ``<log_dir>/train_rank<rank>.log``.
    """
    cfg = config if config is not None else load_logging_config()
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.configure(extra={"run": run_name, "stage": stage, "step": 0, "rank": rank})
    handler_ids: list[int] = []

    if rank == 0:
        handler_ids.append(
            logger.add(
                sys.stderr,
                level=cfg.console_level,
                format=_LOG_FORMAT,
                enqueue=cfg.enqueue,
                diagnose=False,
            )
        )
        handler_ids.append(
            logger.add(
                out_dir / "train.log",
                level=cfg.file_level,
                format=_LOG_FORMAT,
                rotation=cfg.rotation,
                retention=cfg.retention,
                enqueue=cfg.enqueue,
                diagnose=False,
            )
        )
    else:
        handler_ids.append(
            logger.add(
                out_dir / f"train_rank{rank}.log",
                level="WARNING",
                format=_LOG_FORMAT,
                rotation=cfg.rotation,
                retention=cfg.retention,
                enqueue=cfg.enqueue,
                diagnose=False,
            )
        )

    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    return handler_ids


def log_run_metadata(metadata: Mapping[str, Any]) -> None:
    """Log startup run metadata (config path, git commit, seed, versions, device)."""
    for key, value in metadata.items():
        logger.info(f"meta.{key}={value}")
