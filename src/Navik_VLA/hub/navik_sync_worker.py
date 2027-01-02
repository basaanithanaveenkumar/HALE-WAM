"""Incremental artifact sync worker for the NAVIK Hugging Face Hub model repo."""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from Navik_VLA.hub.navik_sync_config import NAVIK_TAGLINE, NavikSyncConfig


def _build_model_card(repo_id: str) -> str:
    """Return the README.md model card content for the NAVIK repository."""
    return (
        "---\n"
        "license: mit\n"
        "tags:\n"
        "- navik\n"
        "- hale-wam\n"
        "- vla\n"
        "- world-model\n"
        "- robotics\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        f"**{NAVIK_TAGLINE}**\n\n"
        "Automated public snapshot repository synced periodically during training runs.\n\n"
        "## Synced Artifacts\n"
        "- `outputs/` — stage checkpoints, resolved YAML configs, logs, and visualizations\n"
        "- `runs/` — per-recipe run artifacts, plots, and rollout animations\n"
        "- TensorBoard event files (`*tfevents*`), training logs (`*.log`), and configs (`*.yaml`, `*.yml`, `*.json`)\n"
        "- Model weights (`*.pt`, `*.safetensors`) and media (`*.gif`, `*.mp4`, `*.png`)\n"
    )


def _matches_any(name: str, rel_path: str, patterns: tuple[str, ...]) -> bool:
    """Return True if either filename or relative path matches any glob pattern."""
    for pat in patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_path, pat):
            return True  # matched filename or relative path
    return False  # no pattern matched


class NavikSyncWorker:
    """Scans watched directories for changed files and uploads atomic snapshots to HF Hub."""

    def __init__(
        self,
        config: NavikSyncConfig,
        watch_dirs: Sequence[str | Path],
        state_file: Path | None = None,
        api: Any | None = None,
    ) -> None:
        """Initialize the worker with sync configuration, watched directories, and optional API."""
        self.config = config  # immutable sync configuration
        self.watch_dirs = [Path(d) for d in watch_dirs]  # normalized directory paths
        if state_file is not None:
            self.state_file = Path(state_file)  # explicit state file override
        elif self.watch_dirs:
            self.state_file = self.watch_dirs[0] / ".navik_sync_state.json"  # default location
        else:
            self.state_file = Path(".navik_sync_state.json")  # fallback when empty
        self._api = api  # optional injected HfApi instance
        self._repo_ready = False  # create repo and card once per worker session

    def _get_api(self) -> Any:
        """Lazily create and cache ``huggingface_hub.HfApi`` when needed."""
        if self._api is None:
            from huggingface_hub import HfApi  # deferred import for offline safety

            self._api = HfApi()  # default token from HF environment
        return self._api  # cached API client

    def _load_state(self) -> dict[str, list[int]]:
        """Load persisted ``{rel_repo_path: [mtime_ns, size]}`` sync state from disk."""
        if not self.state_file.exists():
            return {}  # fresh state on first run
        try:
            raw = json.loads(self.state_file.read_text(encoding="utf-8"))  # read JSON map
            return raw if isinstance(raw, dict) else {}  # guard against malformed root
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to read NAVIK sync state {}: {}", self.state_file, exc)
            return {}  # treat unreadable state as empty

    def _save_state(self, state: dict[str, list[int]]) -> None:
        """Atomically persist sync state via temp file and ``os.replace``."""
        parent = self.state_file.parent  # target directory
        parent.mkdir(parents=True, exist_ok=True)  # ensure directory exists
        fd, tmp_name = tempfile.mkstemp(prefix=".navik_state_", suffix=".tmp", dir=str(parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, indent=2, sort_keys=True)  # serialize deterministic JSON
            os.replace(tmp_name, self.state_file)  # atomic replace
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)  # clean up orphan temp file
            raise

    def ensure_repo(self) -> None:
        """Ensure the target HF model repo exists and upload the NAVIK README card once."""
        if self._repo_ready:
            return  # already ensured in this session
        api = self._get_api()  # lazy client init
        api.create_repo(
            repo_id=self.config.repo_id,
            repo_type="model",
            private=self.config.private,
            exist_ok=True,
        )
        if hasattr(api, "upload_file"):
            card_bytes = _build_model_card(self.config.repo_id).encode("utf-8")  # UTF-8 card bytes
            try:
                api.upload_file(
                    path_or_fileobj=card_bytes,
                    path_in_repo="README.md",
                    repo_id=self.config.repo_id,
                    repo_type="model",
                    commit_message="navik sync: update model card",
                )
            except Exception as exc:
                logger.warning("Non-fatal error uploading NAVIK README.md card: {}", exc)
        self._repo_ready = True  # mark repo initialized

    def scan_changed_files(self) -> list[tuple[Path, str]]:
        """Return ``(abs_path, rel_repo_path)`` pairs for new or modified matching files."""
        prev_state = self._load_state()  # persisted file signatures
        changed: list[tuple[Path, str]] = []  # files requiring upload
        multi_dir = len(self.watch_dirs) > 1  # prefix with dir name when watching multiple roots
        for root in self.watch_dirs:
            if not root.exists():
                continue  # skip missing directories gracefully
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(
                    d for d in dirnames if not _matches_any(d, d, self.config.ignore_patterns)
                )
                for fname in sorted(filenames):
                    abs_path = Path(dirpath) / fname  # full filesystem path
                    rel_to_root = abs_path.relative_to(root).as_posix()  # POSIX relative path
                    rel_repo = f"{root.name}/{rel_to_root}" if multi_dir else rel_to_root
                    if _matches_any(fname, rel_to_root, self.config.ignore_patterns):
                        continue  # excluded by ignore pattern
                    if not _matches_any(fname, rel_to_root, self.config.include_patterns):
                        continue  # not selected by include pattern
                    stat = abs_path.stat()  # file metadata
                    signature = [int(stat.st_mtime_ns), int(stat.st_size)]  # change signature
                    if prev_state.get(rel_repo) != signature:
                        changed.append((abs_path, rel_repo))  # new or modified file
        return changed  # ordered list of pending uploads

    def _stage_files(self, changed: list[tuple[Path, str]], stage_dir: Path) -> dict[str, list[int]]:
        """Copy changed files into ``stage_dir`` and return their captured signatures."""
        staged_state: dict[str, list[int]] = {}  # signatures captured at copy time
        for abs_path, rel_repo in changed:
            dest = stage_dir / rel_repo  # destination in snapshot dir
            dest.parent.mkdir(parents=True, exist_ok=True)  # create nested dirs
            shutil.copy2(abs_path, dest)  # copy with metadata
            stat = abs_path.stat()  # record post-copy signature
            staged_state[rel_repo] = [int(stat.st_mtime_ns), int(stat.st_size)]
        return staged_state  # snapshot manifest

    def sync_once(self) -> dict[str, Any]:
        """Stage and upload changed files; never raises into the calling training loop."""
        try:
            changed = self.scan_changed_files()  # detect delta
            if not changed:
                return {"uploaded": 0, "skipped": True, "error": None}  # nothing to push
            self.ensure_repo()  # ensure repo & model card exist
            api = self._get_api()  # lazy client
            with tempfile.TemporaryDirectory(prefix="navik_stage_") as tmp_dir:
                stage_path = Path(tmp_dir)  # isolated snapshot directory
                staged_state = self._stage_files(changed, stage_path)  # copy before upload
                path_in_repo = self.config.path_in_repo_prefix or None  # optional repo prefix
                api.upload_folder(
                    folder_path=str(stage_path),
                    repo_id=self.config.repo_id,
                    repo_type="model",
                    path_in_repo=path_in_repo,
                    commit_message=f"navik sync: {len(changed)} file(s)",
                )
            merged_state = self._load_state()  # reload latest state before merge
            merged_state.update(staged_state)  # apply uploaded signatures
            self._save_state(merged_state)  # atomic persist after success
            logger.info("NAVIK synced {} file(s) to {}", len(changed), self.config.repo_id)
            return {"uploaded": len(changed), "skipped": False, "error": None}
        except Exception as exc:
            logger.warning("NAVIK sync failed (training continues): {}", exc)
            return {"uploaded": 0, "skipped": False, "error": str(exc)}
