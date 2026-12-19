"""Public Hugging Face Hub cache for converted WebDataset tar shards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger


class HFWebDatasetCache:
    """Checks a public Hugging Face dataset repo for WebDataset shards before generating locally,
    and uploads newly converted shards back to the Hub so subsequent runs skip regeneration.
    """

    def __init__(self, repo_id: str, api: Any | None = None) -> None:
        self.repo_id = repo_id
        self._api = api

    def _get_api(self) -> Any:
        if self._api is None:
            from huggingface_hub import HfApi

            self._api = HfApi()
        return self._api

    @staticmethod
    def _has_local_shards(shard_dir: Path) -> bool:
        return shard_dir.is_dir() and any(shard_dir.glob("*.tar"))

    def restore_if_present(self, root: str | Path, subpath: str) -> bool:
        """Download ``subpath/**`` from ``repo_id`` into ``root`` if present and missing locally."""
        root_path = Path(root)
        shard_dir = root_path / subpath
        if self._has_local_shards(shard_dir):
            return True
        try:
            api = self._get_api()
            files = api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
        except Exception as exc:
            logger.warning("HF WebDataset cache lookup skipped ({}): {}", self.repo_id, exc)
            return False

        prefix = f"{subpath}/"
        if not any(f.startswith(prefix) for f in files):
            return False

        try:
            from huggingface_hub import snapshot_download

            root_path.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=self.repo_id,
                repo_type="dataset",
                allow_patterns=[f"{subpath}/**"],
                local_dir=str(root_path),
            )
            logger.info("Restored WebDataset shards from hf://datasets/{}/{}", self.repo_id, subpath)
            return self._has_local_shards(shard_dir)
        except Exception as exc:
            logger.warning("HF WebDataset cache download failed ({}): {}", self.repo_id, exc)
            return False

    def push_if_absent(self, root: str | Path, subpath: str) -> bool:
        """Upload ``root/subpath`` to the public HF dataset repo when not already cached there."""
        shard_dir = Path(root) / subpath
        if not self._has_local_shards(shard_dir):
            return False
        try:
            api = self._get_api()
            api.create_repo(self.repo_id, repo_type="dataset", exist_ok=True, private=False)
            existing = api.list_repo_files(repo_id=self.repo_id, repo_type="dataset")
            prefix = f"{subpath}/"
            if any(f.startswith(prefix) for f in existing):
                return True
            api.upload_folder(
                folder_path=str(shard_dir),
                path_in_repo=subpath,
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=f"Cache WebDataset shards {subpath}",
            )
            logger.info("Published WebDataset shards to hf://datasets/{}/{}", self.repo_id, subpath)
            return True
        except Exception as exc:
            logger.warning("HF WebDataset cache upload skipped ({}): {}", self.repo_id, exc)
            return False
