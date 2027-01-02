"""Spawn-process background scheduler for periodic NAVIK Hugging Face Hub syncing."""

from __future__ import annotations

import multiprocessing
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from Navik_VLA.hub.navik_sync_config import NavikSyncConfig
from Navik_VLA.hub.navik_sync_worker import NavikSyncWorker


def _run_sync_loop(
    config: NavikSyncConfig,
    watch_dirs: list[str],
    state_file: str | None,
    stop_event: Any,
    sync_count: Any,
) -> None:
    """Module-level picklable worker loop executed inside a spawned daemon process."""
    resolved_state = Path(state_file) if state_file is not None else None  # optional state path
    worker = NavikSyncWorker(config, watch_dirs, state_file=resolved_state)  # construct worker
    while not stop_event.wait(timeout=config.interval_seconds):
        result = worker.sync_once()  # periodic incremental upload
        if sync_count is not None and not result.get("skipped") and result.get("error") is None:
            sync_count.value += 1  # record completed upload batch
    if stop_event.is_set() and config.sync_on_exit:
        result = worker.sync_once()  # final flush on clean shutdown
        if sync_count is not None and not result.get("skipped") and result.get("error") is None:
            sync_count.value += 1  # record final flush batch


class NavikBackgroundSync:
    """Manages a spawned daemon process that periodically syncs training artifacts to HF Hub."""

    def __init__(
        self,
        config: NavikSyncConfig,
        watch_dirs: Sequence[str | Path],
        state_file: Path | None = None,
    ) -> None:
        """Initialize the background sync controller without starting any process."""
        self.config = config  # immutable sync settings
        self.watch_dirs = [str(Path(d)) for d in watch_dirs]  # picklable dir strings
        self.state_file = str(state_file) if state_file is not None else None  # picklable path
        self._ctx = multiprocessing.get_context("spawn")  # safe spawn context for CUDA/fork safety
        self._stop_event: Any | None = None  # created on start()
        self._process: Any | None = None  # spawned daemon process
        self._sync_count: Any | None = None  # shared counter across processes

    @property
    def is_running(self) -> bool:
        """Return True while the spawned background sync process is alive."""
        return self._process is not None and bool(self._process.is_alive())

    def start(self) -> None:
        """Spawn the background sync daemon if enabled and not already running."""
        if not self.config.enabled or self.is_running:
            return  # no-op when disabled or already active
        self._stop_event = self._ctx.Event()  # shutdown signal
        self._sync_count = self._ctx.Value("i", 0)  # completed sync counter
        self._process = self._ctx.Process(
            target=_run_sync_loop,
            args=(self.config, self.watch_dirs, self.state_file, self._stop_event, self._sync_count),
            daemon=True,
            name="navik-hf-sync",
        )
        self._process.start()  # launch parallel process
        logger.info(
            "Started NAVIK background sync (repo={}, interval={}s, pid={})",
            self.config.repo_id,
            self.config.interval_seconds,
            self._process.pid,
        )

    def stop(self, timeout: float = 30.0) -> None:
        """Signal shutdown, wait up to ``timeout`` seconds, and terminate if still alive."""
        try:
            if self._stop_event is not None:
                self._stop_event.set()  # wake loop for final flush
            if self._process is not None:
                self._process.join(timeout=timeout)  # wait gracefully
                if self._process.is_alive():
                    logger.warning("NAVIK background sync did not exit in {}s; terminating.", timeout)
                    self._process.terminate()  # force stop hung uploader
                    self._process.join(timeout=5.0)  # reap terminated child
        except Exception as exc:
            logger.warning("Error stopping NAVIK background sync: {}", exc)
        finally:
            self._process = None  # release handle

    def __enter__(self) -> NavikBackgroundSync:
        """Start the background sync process when entering a context manager."""
        self.start()  # launch sync loop
        return self  # expose handle to caller

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        """Stop the background sync process cleanly without suppressing caller exceptions."""
        self.stop()  # signal final flush and join
        return False  # propagate any caller exception
