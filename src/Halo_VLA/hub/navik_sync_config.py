"""Configuration dataclass for parallel NAVIK Hugging Face Hub syncing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_NAVIK_REPO_ID = "naveenkumarbasaanitha/NAVIK"
NAVIK_TAGLINE = "NAVIK — Sailor, Navigator: Planning a Path Through the World"
DEFAULT_INCLUDE_PATTERNS: tuple[str, ...] = (
    "*.pt",
    "*.safetensors",
    "*.yaml",
    "*.yml",
    "*.json",
    "*.log",
    "*.gif",
    "*.mp4",
    "*.png",
    "*tfevents*",
)
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    "*.tmp",
    "*.lock",
    "*.pyc",
    "*__pycache__*",
    "*.navik_sync_state.json",
)


def _require_bool(raw: Mapping[str, Any], key: str, default: bool) -> bool:
    """Return a validated boolean field from ``raw``."""
    value = raw.get(key, default)  # lookup with default
    if not isinstance(value, bool):
        raise ValueError(f"hf_sync.{key} must be a bool, got {type(value).__name__}: {value!r}")
    return value  # validated bool


def _resolve_interval_seconds(raw: Mapping[str, Any], default: float) -> float:
    """Resolve ``interval_hours`` or ``interval_seconds`` to a positive float."""
    if "interval_hours" in raw and raw["interval_hours"] is not None:
        seconds = float(raw["interval_hours"]) * 3600.0  # convert hours to seconds
    elif "interval_seconds" in raw and raw["interval_seconds"] is not None:
        seconds = float(raw["interval_seconds"])  # direct seconds value
    else:
        seconds = default  # default 2-hour cadence
    if seconds <= 0.0:
        raise ValueError(
            f"hf_sync interval must be positive (> 0 seconds), got {seconds}. "
            "Set interval_hours or interval_seconds to a positive number."
        )
    return seconds  # validated positive interval


def _resolve_patterns(raw: Mapping[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Normalize a pattern sequence into a tuple of strings."""
    value = raw.get(key)  # optional override
    if value is None:
        return default  # keep default tuple
    return tuple(str(item) for item in value)  # coerce elements to str


@dataclass(frozen=True)
class NavikSyncConfig:
    """Immutable configuration controlling periodic background sync to Hugging Face Hub."""

    repo_id: str = DEFAULT_NAVIK_REPO_ID
    private: bool = False
    interval_seconds: float = 7200.0
    enabled: bool = True
    sync_on_exit: bool = True
    path_in_repo_prefix: str = ""
    include_patterns: tuple[str, ...] = DEFAULT_INCLUDE_PATTERNS
    ignore_patterns: tuple[str, ...] = DEFAULT_IGNORE_PATTERNS

    def __post_init__(self) -> None:
        """Validate direct constructor arguments as strictly as ``from_mapping``."""
        if not isinstance(self.repo_id, str) or not self.repo_id.strip():
            raise ValueError(
                "hf_sync.repo_id must be a non-empty '<owner>/<name>' repository id."
            )
        if not isinstance(self.private, bool):
            raise ValueError(f"hf_sync.private must be a bool, got {type(self.private).__name__}.")
        if not isinstance(self.enabled, bool):
            raise ValueError(f"hf_sync.enabled must be a bool, got {type(self.enabled).__name__}.")
        if not isinstance(self.sync_on_exit, bool):
            raise ValueError(
                f"hf_sync.sync_on_exit must be a bool, got {type(self.sync_on_exit).__name__}."
            )
        if float(self.interval_seconds) <= 0.0:
            raise ValueError(
                f"hf_sync interval must be positive (> 0 seconds), got {self.interval_seconds}."
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> NavikSyncConfig:
        """Build a validated ``NavikSyncConfig`` from a YAML/dict mapping."""
        if raw is None:
            return cls()  # default public 2-hour config
        repo_raw = raw.get("repo_id", DEFAULT_NAVIK_REPO_ID)  # target repo id
        repo_id = "" if repo_raw is None else str(repo_raw).strip()  # trim whitespace
        if not repo_id:
            raise ValueError(
                "hf_sync.repo_id must be a non-empty '<owner>/<name>' repository id."
            )
        private = _require_bool(raw, "private", False)  # default public
        enabled = _require_bool(raw, "enabled", True)  # default enabled
        sync_on_exit = _require_bool(raw, "sync_on_exit", True)  # default flush on exit
        interval_seconds = _resolve_interval_seconds(raw, 7200.0)  # positive seconds
        prefix_raw = raw.get("path_in_repo_prefix", "")  # optional remote prefix
        prefix = "" if prefix_raw is None else str(prefix_raw).strip()  # trimmed prefix
        include_patterns = _resolve_patterns(raw, "include_patterns", DEFAULT_INCLUDE_PATTERNS)
        ignore_patterns = _resolve_patterns(raw, "ignore_patterns", DEFAULT_IGNORE_PATTERNS)
        return cls(
            repo_id=repo_id,
            private=private,
            interval_seconds=interval_seconds,
            enabled=enabled,
            sync_on_exit=sync_on_exit,
            path_in_repo_prefix=prefix,
            include_patterns=include_patterns,
            ignore_patterns=ignore_patterns,
        )
