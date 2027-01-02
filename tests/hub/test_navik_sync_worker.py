"""Tests for Navik_VLA.hub.navik_sync_worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from Navik_VLA.hub.navik_sync_config import NAVIK_TAGLINE, NavikSyncConfig
from Navik_VLA.hub.navik_sync_worker import NavikSyncWorker


class _FakeHfApi:
    """Minimal in-memory fake for HuggingFace Hub API calls."""

    def __init__(self, upload_folder_error: Exception | None = None) -> None:
        self.create_repo_calls: list[dict[str, Any]] = []
        self.upload_file_calls: list[dict[str, Any]] = []
        self.upload_folder_calls: list[dict[str, Any]] = []
        self.upload_folder_error = upload_folder_error

    def create_repo(self, **kwargs: Any) -> None:
        """Record a create_repo call."""
        self.create_repo_calls.append(kwargs)

    def upload_file(self, **kwargs: Any) -> None:
        """Record an upload_file call and capture uploaded text content."""
        payload = kwargs.get("path_or_fileobj")
        content = ""
        if isinstance(payload, bytes):
            content = payload.decode("utf-8", errors="replace")
        elif isinstance(payload, (str, Path)):
            path = Path(payload)
            if path.is_file():
                content = path.read_text(encoding="utf-8", errors="replace")
        elif hasattr(payload, "read"):
            raw = payload.read()
            content = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        self.upload_file_calls.append({**kwargs, "_content": content})

    def upload_folder(self, **kwargs: Any) -> None:
        """Record an upload_folder call and snapshot staged files."""
        if self.upload_folder_error is not None:
            raise self.upload_folder_error
        folder_path = Path(kwargs["folder_path"])
        staged = sorted(
            str(p.relative_to(folder_path))
            for p in folder_path.rglob("*")
            if p.is_file()
        )
        self.upload_folder_calls.append({**kwargs, "_staged_files": staged})


def test_ensure_repo_creates_public_model_repo_and_readme_once(tmp_path: Path) -> None:
    """Verify ensure_repo creates a public model repo and uploads README once."""
    api = _FakeHfApi()
    cfg = NavikSyncConfig(repo_id="naveenkumarbasaanitha/NAVIK", private=False)
    worker = NavikSyncWorker(
        config=cfg,
        watch_dirs=[tmp_path],
        state_file=tmp_path / "state.json",
        api=api,
    )

    worker.ensure_repo()
    worker.ensure_repo()

    assert len(api.create_repo_calls) == 1
    repo_call = api.create_repo_calls[0]
    assert repo_call["repo_id"] == cfg.repo_id
    assert repo_call["repo_type"] == "model"
    assert repo_call["private"] is False
    assert repo_call["exist_ok"] is True

    assert len(api.upload_file_calls) == 1
    readme_call = api.upload_file_calls[0]
    assert readme_call["path_in_repo"] == "README.md"
    assert NAVIK_TAGLINE in readme_call["_content"]


def test_sync_once_uploads_matching_artifacts_and_excludes_ignored(tmp_path: Path) -> None:
    """Verify sync_once stages matching artifacts and excludes ignored extensions."""
    watch_dir = tmp_path / "run"
    (watch_dir / "tb").mkdir(parents=True)
    (watch_dir / "tb" / "events.out.tfevents.123").write_bytes(b"tb-event")
    (watch_dir / "resolved_recipe.yaml").write_text("name: test\n", encoding="utf-8")
    (watch_dir / "checkpoint.pt").write_bytes(b"weights")
    (watch_dir / "train.log").write_text("epoch 1\n", encoding="utf-8")
    (watch_dir / "quadrant.gif").write_bytes(b"GIF89a")

    # Ignored files that must not be uploaded.
    (watch_dir / "scratch.tmp").write_text("temp", encoding="utf-8")
    (watch_dir / "run.lock").write_text("locked", encoding="utf-8")
    (watch_dir / "cache.pyc").write_bytes(b"\x00\x01")

    api = _FakeHfApi()
    cfg = NavikSyncConfig()
    worker = NavikSyncWorker(
        config=cfg,
        watch_dirs=[watch_dir],
        state_file=tmp_path / "state.json",
        api=api,
    )

    result = worker.sync_once()

    assert result["uploaded"] == 5
    assert result["skipped"] is False
    assert result["error"] is None
    assert len(api.upload_folder_calls) == 1

    staged_files = api.upload_folder_calls[0]["_staged_files"]
    staged_names = {Path(rel).name for rel in staged_files}
    assert {
        "events.out.tfevents.123",
        "resolved_recipe.yaml",
        "checkpoint.pt",
        "train.log",
        "quadrant.gif",
    }.issubset(staged_names)
    assert "scratch.tmp" not in staged_names
    assert "run.lock" not in staged_names
    assert "cache.pyc" not in staged_names


def test_sync_once_deduplicates_unchanged_and_uploads_only_modified(tmp_path: Path) -> None:
    """Verify unchanged files are skipped and only modified files are re-uploaded."""
    watch_dir = tmp_path / "run"
    watch_dir.mkdir()
    train_log = watch_dir / "train.log"
    recipe_yaml = watch_dir / "resolved_recipe.yaml"
    train_log.write_text("epoch 1\n", encoding="utf-8")
    recipe_yaml.write_text("name: exp\n", encoding="utf-8")

    api = _FakeHfApi()
    worker = NavikSyncWorker(
        config=NavikSyncConfig(),
        watch_dirs=[watch_dir],
        state_file=tmp_path / "state.json",
        api=api,
    )

    first = worker.sync_once()
    assert first["uploaded"] == 2
    assert first["skipped"] is False
    assert first["error"] is None

    second = worker.sync_once()
    assert second["uploaded"] == 0
    assert second["skipped"] is True
    assert second["error"] is None
    assert len(api.upload_folder_calls) == 1

    # Modify only train.log and verify only that file is uploaded.
    train_log.write_text("epoch 1\nepoch 2\n", encoding="utf-8")
    third = worker.sync_once()
    assert third["uploaded"] == 1
    assert third["skipped"] is False
    assert third["error"] is None
    assert len(api.upload_folder_calls) == 2

    staged_names = {Path(rel).name for rel in api.upload_folder_calls[1]["_staged_files"]}
    assert staged_names == {"train.log"}


def test_sync_once_missing_watch_dir_skips_cleanly(tmp_path: Path) -> None:
    """Verify a non-existent watch directory skips without error."""
    missing_dir = tmp_path / "does_not_exist"
    api = _FakeHfApi()
    worker = NavikSyncWorker(
        config=NavikSyncConfig(),
        watch_dirs=[missing_dir],
        state_file=tmp_path / "state.json",
        api=api,
    )

    result = worker.sync_once()

    assert result["skipped"] is True
    assert result["error"] is None
    assert len(api.upload_folder_calls) == 0


def test_sync_once_upload_error_is_caught_and_not_recorded_in_state(tmp_path: Path) -> None:
    """Verify upload failures do not raise and do not mark failed files as synced."""
    watch_dir = tmp_path / "run"
    watch_dir.mkdir()
    (watch_dir / "train.log").write_text("epoch 1\n", encoding="utf-8")

    api = _FakeHfApi(upload_folder_error=RuntimeError("network down"))
    worker = NavikSyncWorker(
        config=NavikSyncConfig(),
        watch_dirs=[watch_dir],
        state_file=tmp_path / "state.json",
        api=api,
    )

    failed = worker.sync_once()
    assert failed["uploaded"] == 0
    assert failed["skipped"] is False
    assert failed["error"] is not None
    assert "network down" in str(failed["error"])

    # Once network recovers, the previously failed file must still be uploaded.
    api.upload_folder_error = None
    recovered = worker.sync_once()
    assert recovered["uploaded"] == 1
    assert recovered["skipped"] is False
    assert recovered["error"] is None
