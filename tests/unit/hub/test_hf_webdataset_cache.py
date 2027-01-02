"""Unit tests for HFWebDatasetCache public Hugging Face WebDataset shard caching."""

from __future__ import annotations

import tempfile
from pathlib import Path

from Navik_VLA.hub.hf_webdataset_cache import HFWebDatasetCache


class _FakeHfApi:
    def __init__(self, files: list[str] | None = None) -> None:
        self.files = files or []
        self.created: list[tuple[str, bool]] = []
        self.uploaded: list[tuple[str, str, str]] = []

    def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
        return list(self.files)

    def create_repo(self, repo_id: str, repo_type: str = "dataset", exist_ok: bool = True, private: bool = False) -> None:
        self.created.append((repo_id, private))

    def upload_folder(self, folder_path: str, path_in_repo: str, repo_id: str, repo_type: str = "dataset", commit_message: str = "") -> None:
        self.uploaded.append((folder_path, path_in_repo, repo_id))


def test_hf_webdataset_cache_push_and_skip_when_present() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        subpath = "simulation_bc-train-abc123"
        shard_dir = root / subpath
        shard_dir.mkdir(parents=True)
        (shard_dir / "shard-000000.tar").write_bytes(b"tar-bytes")

        # 1. Local shards already exist -> restore_if_present returns True without network.
        api = _FakeHfApi(files=[])
        cache = HFWebDatasetCache("naveenkumarbasaanitha/hale-wam-wds-cache", api=api)
        assert cache.restore_if_present(root, subpath) is True

        # 2. Absent on HF -> push_if_absent creates public repo and uploads folder.
        assert cache.push_if_absent(root, subpath) is True
        assert api.created == [("naveenkumarbasaanitha/hale-wam-wds-cache", False)]
        assert len(api.uploaded) == 1 and api.uploaded[0][1] == subpath

        # 3. Already present on HF -> push_if_absent skips re-upload.
        api2 = _FakeHfApi(files=[f"{subpath}/shard-000000.tar"])
        cache2 = HFWebDatasetCache("naveenkumarbasaanitha/hale-wam-wds-cache", api=api2)
        assert cache2.push_if_absent(root, subpath) is True
        assert not api2.uploaded


def test_hf_webdataset_cache_404_returns_false_cleanly() -> None:
    class RepositoryNotFoundError(Exception):
        pass

    class _MissingRepoApi(_FakeHfApi):
        def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
            raise RepositoryNotFoundError(f"404 not found: {repo_id}")

    with tempfile.TemporaryDirectory() as tmpdir:
        cache = HFWebDatasetCache("owner/missing-wds-cache", api=_MissingRepoApi())
        assert cache.restore_if_present(Path(tmpdir), "simulation_bc-train-xyz") is False


def test_hf_webdataset_cache_skips_oversized_upload() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        subpath = "simulation_bc-train-big"
        shard_dir = root / subpath
        shard_dir.mkdir(parents=True)
        (shard_dir / "shard-000000.tar").write_bytes(b"x" * 1024)

        api = _FakeHfApi(files=[])
        cache = HFWebDatasetCache("naveenkumarbasaanitha/hale-wam-wds-cache", api=api, max_upload_gb=1e-9)
        assert cache.push_if_absent(root, subpath) is False
        assert not api.created
        assert not api.uploaded
