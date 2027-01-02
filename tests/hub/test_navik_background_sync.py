"""Tests for Navik_VLA.hub.navik_background_sync."""

from __future__ import annotations

from pathlib import Path

from Navik_VLA.hub.navik_background_sync import NavikBackgroundSync
from Navik_VLA.hub.navik_sync_config import NavikSyncConfig


def test_background_sync_disabled_is_noop(tmp_path: Path) -> None:
    """Verify start() and context manager are no-ops when enabled=False."""
    cfg = NavikSyncConfig(enabled=False)
    sync = NavikBackgroundSync(
        config=cfg,
        watch_dirs=[tmp_path],
        state_file=tmp_path / "state.json",
    )

    sync.start()
    assert sync.is_running is False

    with sync as active:
        assert active is sync
        assert sync.is_running is False

    assert sync.is_running is False


def test_background_sync_context_manager_spawns_and_stops_cleanly(tmp_path: Path) -> None:
    """Verify context manager spawns a background process and stops cleanly on exit."""
    watch_dir = tmp_path / "empty_watch"
    watch_dir.mkdir()
    cfg = NavikSyncConfig(enabled=True, interval_seconds=0.5, sync_on_exit=False)
    sync = NavikBackgroundSync(
        config=cfg,
        watch_dirs=[watch_dir],
        state_file=tmp_path / "state.json",
    )

    with sync as active:
        assert active is sync
        assert sync.is_running is True

    assert sync.is_running is False


def test_background_sync_stop_is_idempotent(tmp_path: Path) -> None:
    """Verify calling stop() twice is safe and idempotent."""
    watch_dir = tmp_path / "empty_watch"
    watch_dir.mkdir()
    cfg = NavikSyncConfig(enabled=True, interval_seconds=0.5, sync_on_exit=False)
    sync = NavikBackgroundSync(
        config=cfg,
        watch_dirs=[watch_dir],
        state_file=tmp_path / "state.json",
    )

    sync.start()
    assert sync.is_running is True

    sync.stop()
    assert sync.is_running is False

    sync.stop()
    assert sync.is_running is False
