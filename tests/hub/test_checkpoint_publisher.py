"""Unit tests for ``Navik_VLA.hub.checkpoint_publisher.CheckpointPublisher``."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

from Navik_VLA.hub import checkpoint_publisher as cp_mod
from Navik_VLA.hub.checkpoint_publisher import (
    BEST_METRIC_FILE,
    DEFAULT_REPO_ID,
    CheckpointPublisher,
)


class _FakeHfApi:
    """Minimal in-memory stand-in for ``huggingface_hub.HfApi``."""

    def __init__(self) -> None:
        self.create_repo_calls: list[dict[str, Any]] = []
        self.upload_folder_calls: list[dict[str, Any]] = []
        self.uploaded_files_snapshot: list[str] = []
        self.uploaded_best_metric: dict[str, Any] | None = None

    def create_repo(
        self,
        repo_id: str,
        *,
        repo_type: str = "model",
        exist_ok: bool = False,
        private: bool = False,
    ) -> str:
        """Record a ``create_repo`` call without network access."""
        call = {
            "repo_id": repo_id,
            "repo_type": repo_type,
            "exist_ok": exist_ok,
            "private": private,
        }
        self.create_repo_calls.append(call)
        return f"https://huggingface.co/{repo_id}"

    def upload_folder(self, **kwargs: Any) -> str:
        """Record an ``upload_folder`` call and snapshot staged artifacts."""
        self.upload_folder_calls.append(kwargs)
        folder_path = kwargs.get("folder_path")
        if folder_path is not None:
            root = Path(folder_path)
            files = sorted(
                p.relative_to(root).as_posix()
                for p in root.rglob("*")
                if p.is_file()
            )
            self.uploaded_files_snapshot = files
            best_file = root / BEST_METRIC_FILE
            if best_file.is_file():
                self.uploaded_best_metric = json.loads(
                    best_file.read_text(encoding="utf-8")
                )
        return "commit-sha"


def _make_stage_dir(root: Path, stage: str = "stage1") -> Path:
    """Create a synthetic checkpoint directory with weights, configs, metrics, and LoRA."""
    stage_dir = root / stage
    stage_dir.mkdir(parents=True, exist_ok=True)
    (stage_dir / "model.pt").write_bytes(b"pt-bytes")
    (stage_dir / "config.yaml").write_text("lr: 1.0e-4\n", encoding="utf-8")
    (stage_dir / "metrics.json").write_text('{"val_loss": 0.25}\n', encoding="utf-8")
    lora_dir = stage_dir / "lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    (lora_dir / "adapter_config.json").write_text('{"r": 8}\n', encoding="utf-8")
    (lora_dir / "adapter_model.safetensors").write_bytes(b"lora-bytes")
    return stage_dir


def _patch_remote_metric(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: Any | None = None,
    exc: Exception | None = None,
) -> list[dict[str, Any]]:
    """Patch ``hf_hub_download`` to return a local JSON file or raise ``exc``."""
    calls: list[dict[str, Any]] = []

    def _fake_download(*args: Any, **kwargs: Any) -> str:
        calls.append({"args": args, "kwargs": kwargs})
        if exc is not None:
            raise exc
        remote_file = tmp_path / "remote_best_metric.json"
        remote_file.write_text(json.dumps(payload), encoding="utf-8")
        return str(remote_file)

    monkeypatch.setattr(cp_mod, "hf_hub_download", _fake_download)
    return calls


def test_module_constants() -> None:
    """Default repo id and best-metric filename match the specification."""
    assert DEFAULT_REPO_ID == "naveenkumarbasaanitha/hale-wam-checkpoints"
    assert BEST_METRIC_FILE == "best_metric.json"


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("higher_is_better", [True, False])
@pytest.mark.parametrize("current", [None, 0.5, math.nan, math.inf, -math.inf])
def test_is_metric_better_rejects_non_finite_candidate(
    bad_value: float,
    higher_is_better: bool,
    current: float | None,
) -> None:
    """Non-finite candidates never count as improvements."""
    result = CheckpointPublisher.is_metric_better(bad_value, current, higher_is_better)
    assert result is False


@pytest.mark.parametrize("current", [None, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("higher_is_better", [True, False])
@pytest.mark.parametrize("candidate", [-10.0, 0.0, 1.5])
def test_is_metric_better_accepts_finite_over_missing_or_non_finite_current(
    current: float | None,
    higher_is_better: bool,
    candidate: float,
) -> None:
    """Any finite candidate improves on a missing or non-finite current metric."""
    result = CheckpointPublisher.is_metric_better(candidate, current, higher_is_better)
    assert result is True


@pytest.mark.parametrize(
    ("candidate", "current", "higher_is_better", "expected"),
    [
        (0.8, 0.7, True, True),
        (0.7, 0.7, True, False),
        (0.6, 0.7, True, False),
        (0.2, 0.3, False, True),
        (0.3, 0.3, False, False),
        (0.4, 0.3, False, False),
    ],
)
def test_is_metric_better_strict_comparison(
    candidate: float,
    current: float,
    higher_is_better: bool,
    expected: bool,
) -> None:
    """Comparison uses strict ``>`` when maximizing and strict ``<`` when minimizing."""
    result = CheckpointPublisher.is_metric_better(candidate, current, higher_is_better)
    assert result is expected


def _make_missing_response() -> MagicMock:
    """Create a minimal HTTP 404 response mock for ``huggingface_hub`` errors."""
    response = MagicMock()
    response.status_code = 404
    response.headers = {}
    response.text = "Not Found"
    return response


@pytest.mark.parametrize(
    "exc",
    [
        EntryNotFoundError("file not found"),
        RepositoryNotFoundError("repo not found", response=_make_missing_response()),
    ],
)
def test_fetch_remote_best_metric_returns_none_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    exc: Exception,
) -> None:
    """Missing remote file or repository returns ``None``."""
    _patch_remote_metric(monkeypatch, tmp_path, exc=exc)
    publisher = CheckpointPublisher(repo_id="org/repo", api=_FakeHfApi())
    result = publisher.fetch_remote_best_metric("stage1")
    assert result is None


def test_fetch_remote_best_metric_parses_valid_dict(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Existing remote JSON dict is returned parsed."""
    expected = {
        "stage": "stage2",
        "metric_name": "val_loss",
        "metric_value": 0.42,
        "higher_is_better": False,
    }
    calls = _patch_remote_metric(monkeypatch, tmp_path, payload=expected)
    publisher = CheckpointPublisher(repo_id="org/repo", api=_FakeHfApi())
    result = publisher.fetch_remote_best_metric("stage2")
    assert result == expected
    assert len(calls) == 1
    call = calls[0]
    joined = f"{call['args']} {call['kwargs']}"
    assert "org/repo" in joined
    assert f"stage2/{BEST_METRIC_FILE}" in joined


@pytest.mark.parametrize("bad_payload", [[1, 2, 3], "text", 42, None])
def test_fetch_remote_best_metric_raises_on_non_dict_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_payload: Any,
) -> None:
    """Non-dict JSON payload raises ``ValueError``."""
    _patch_remote_metric(monkeypatch, tmp_path, payload=bad_payload)
    publisher = CheckpointPublisher(repo_id="org/repo", api=_FakeHfApi())
    with pytest.raises(ValueError):
        publisher.fetch_remote_best_metric("stage1")


def test_publish_if_better_raises_when_stage_dir_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Missing ``stage_dir`` raises ``FileNotFoundError`` without uploading."""
    _patch_remote_metric(monkeypatch, tmp_path, exc=EntryNotFoundError("absent"))
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        publisher.publish_if_better(
            stage="stage1",
            stage_dir=missing,
            metric_name="val_loss",
            metric_value=0.1,
            higher_is_better=False,
            staging_dir=tmp_path / "staging",
        )
    assert api.upload_folder_calls == []


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_publish_if_better_skips_non_finite_metric(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_value: float,
) -> None:
    """Non-finite ``metric_value`` returns ``False`` and skips upload."""
    _patch_remote_metric(monkeypatch, tmp_path, exc=EntryNotFoundError("absent"))
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    stage_dir = _make_stage_dir(tmp_path)
    published = publisher.publish_if_better(
        stage="stage1",
        stage_dir=stage_dir,
        metric_name="val_loss",
        metric_value=bad_value,
        higher_is_better=False,
        staging_dir=tmp_path / "staging",
    )
    assert published is False
    assert api.upload_folder_calls == []
    assert api.create_repo_calls == []


@pytest.mark.parametrize(
    ("candidate", "remote", "higher_is_better"),
    [
        (0.5, 0.5, True),
        (0.4, 0.5, True),
        (0.5, 0.5, False),
        (0.6, 0.5, False),
    ],
)
def test_publish_if_better_skips_when_remote_is_equal_or_better(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    candidate: float,
    remote: float,
    higher_is_better: bool,
) -> None:
    """Tie or worse metric returns ``False`` without calling ``upload_folder``."""
    _patch_remote_metric(
        monkeypatch,
        tmp_path,
        payload={
            "stage": "stage1",
            "metric_name": "score",
            "metric_value": remote,
            "higher_is_better": higher_is_better,
        },
    )
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    stage_dir = _make_stage_dir(tmp_path)
    published = publisher.publish_if_better(
        stage="stage1",
        stage_dir=stage_dir,
        metric_name="score",
        metric_value=candidate,
        higher_is_better=higher_is_better,
        staging_dir=tmp_path / "staging",
    )
    assert published is False
    assert api.upload_folder_calls == []


@pytest.mark.parametrize("private", [False, True])
def test_publish_if_better_uploads_when_no_remote_metric_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    private: bool,
) -> None:
    """First upload stages weights, configs, metrics, LoRA, and ``best_metric.json``."""
    _patch_remote_metric(monkeypatch, tmp_path, exc=EntryNotFoundError("absent"))
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", private=private, api=api)
    stage_dir = _make_stage_dir(tmp_path, stage="stage1")
    staging_dir = tmp_path / "staging"
    extra = {"epoch": 3, "step": 1200}

    published = publisher.publish_if_better(
        stage="stage1",
        stage_dir=stage_dir,
        metric_name="val_loss",
        metric_value=0.25,
        higher_is_better=False,
        staging_dir=staging_dir,
        extra_metadata=extra,
    )

    assert published is True
    assert api.create_repo_calls == [
        {
            "repo_id": "org/repo",
            "repo_type": "model",
            "exist_ok": True,
            "private": private,
        }
    ]
    assert len(api.upload_folder_calls) == 1
    upload_kwargs = api.upload_folder_calls[0]
    assert upload_kwargs.get("path_in_repo") == "stage1"
    assert upload_kwargs.get("repo_id") == "org/repo"

    assert "model.pt" in api.uploaded_files_snapshot
    assert "config.yaml" in api.uploaded_files_snapshot
    assert "metrics.json" in api.uploaded_files_snapshot
    assert BEST_METRIC_FILE in api.uploaded_files_snapshot
    assert any(path.startswith("lora/") for path in api.uploaded_files_snapshot)

    assert api.uploaded_best_metric == {
        "stage": "stage1",
        "metric_name": "val_loss",
        "metric_value": 0.25,
        "higher_is_better": False,
        "epoch": 3,
        "step": 1200,
    }


@pytest.mark.parametrize(
    ("candidate", "remote", "higher_is_better"),
    [
        (0.85, 0.70, True),
        (0.15, 0.30, False),
    ],
)
def test_publish_if_better_uploads_when_strictly_better_than_remote(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    candidate: float,
    remote: float,
    higher_is_better: bool,
) -> None:
    """Strictly improving candidate replaces remote best metric and uploads."""
    _patch_remote_metric(
        monkeypatch,
        tmp_path,
        payload={
            "stage": "stage2",
            "metric_name": "success_rate",
            "metric_value": remote,
            "higher_is_better": higher_is_better,
        },
    )
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    stage_dir = _make_stage_dir(tmp_path, stage="stage2")

    published = publisher.publish_if_better(
        stage="stage2",
        stage_dir=stage_dir,
        metric_name="success_rate",
        metric_value=candidate,
        higher_is_better=higher_is_better,
        staging_dir=tmp_path / "staging",
    )

    assert published is True
    assert len(api.upload_folder_calls) == 1
    assert api.upload_folder_calls[0].get("path_in_repo") == "stage2"
    assert api.uploaded_best_metric is not None
    assert api.uploaded_best_metric["stage"] == "stage2"
    assert api.uploaded_best_metric["metric_name"] == "success_rate"
    assert api.uploaded_best_metric["metric_value"] == candidate
    assert api.uploaded_best_metric["higher_is_better"] is higher_is_better


def test_publish_if_better_cleans_stale_files_when_reusing_staging_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reusing ``staging_dir`` removes stale ``.pt`` files from earlier publishes."""
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    shared_staging = tmp_path / "staging"

    # First publish writes stale_v1.pt into shared_staging/stage1.
    _patch_remote_metric(monkeypatch, tmp_path, exc=EntryNotFoundError("absent"))
    first_dir = _make_stage_dir(tmp_path / "run1", stage="stage1")
    (first_dir / "stale_v1.pt").write_bytes(b"old-weights")
    assert publisher.publish_if_better(
        stage="stage1",
        stage_dir=first_dir,
        metric_name="val_loss",
        metric_value=0.5,
        higher_is_better=False,
        staging_dir=shared_staging,
    )
    assert "stale_v1.pt" in api.uploaded_files_snapshot

    # Second publish improves the metric and has only fresh_v2.pt.
    _patch_remote_metric(
        monkeypatch,
        tmp_path,
        payload={
            "stage": "stage1",
            "metric_name": "val_loss",
            "metric_value": 0.5,
            "higher_is_better": False,
        },
    )
    second_dir = _make_stage_dir(tmp_path / "run2", stage="stage1")
    (second_dir / "fresh_v2.pt").write_bytes(b"new-weights")
    assert publisher.publish_if_better(
        stage="stage1",
        stage_dir=second_dir,
        metric_name="val_loss",
        metric_value=0.2,
        higher_is_better=False,
        staging_dir=shared_staging,
    )
    assert "fresh_v2.pt" in api.uploaded_files_snapshot
    assert "stale_v1.pt" not in api.uploaded_files_snapshot


def test_publish_if_better_treats_null_remote_metric_value_as_absent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Remote ``{"metric_value": null}`` is treated as missing and allows upload."""
    _patch_remote_metric(monkeypatch, tmp_path, payload={"metric_value": None})
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    stage_dir = _make_stage_dir(tmp_path, stage="stage1")

    published = publisher.publish_if_better(
        stage="stage1",
        stage_dir=stage_dir,
        metric_name="val_loss",
        metric_value=0.3,
        higher_is_better=False,
        staging_dir=tmp_path / "staging",
    )

    assert published is True
    assert len(api.upload_folder_calls) == 1


@pytest.mark.parametrize(
    ("metric_name", "higher_is_better"),
    [
        ("different_metric", False),
        ("val_loss", True),
    ],
)
def test_publish_if_better_raises_on_remote_metric_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    metric_name: str,
    higher_is_better: bool,
) -> None:
    """Mismatched ``metric_name`` or ``higher_is_better`` raises ``ValueError``."""
    _patch_remote_metric(
        monkeypatch,
        tmp_path,
        payload={
            "stage": "stage1",
            "metric_name": "val_loss",
            "metric_value": 0.4,
            "higher_is_better": False,
        },
    )
    api = _FakeHfApi()
    publisher = CheckpointPublisher(repo_id="org/repo", api=api)
    stage_dir = _make_stage_dir(tmp_path, stage="stage1")

    with pytest.raises(ValueError):
        publisher.publish_if_better(
            stage="stage1",
            stage_dir=stage_dir,
            metric_name=metric_name,
            metric_value=0.2,
            higher_is_better=higher_is_better,
            staging_dir=tmp_path / "staging",
        )
    assert api.upload_folder_calls == []


def test_fetch_remote_best_metric_raises_on_invalid_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Corrupt JSON in remote ``best_metric.json`` raises ``ValueError``."""
    bad_file = tmp_path / "corrupt_best_metric.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(cp_mod, "hf_hub_download", lambda *args, **kwargs: str(bad_file))

    publisher = CheckpointPublisher(repo_id="org/repo", api=_FakeHfApi())
    with pytest.raises(ValueError):
        publisher.fetch_remote_best_metric("stage1")
