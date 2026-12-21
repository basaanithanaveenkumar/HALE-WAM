"""Public Hugging Face Hub cache for converted WebDataset tar shards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from loguru import logger


class HFWebDatasetCache:
    """Checks a public Hugging Face dataset repo for WebDataset shards before generating locally,
    and uploads newly converted shards back to the Hub so subsequent runs skip regeneration.
    """

    def __init__(
        self,
        repo_id: str,
        api: Any | None = None,
        max_upload_gb: float | None = 5.0,
    ) -> None:
        self.repo_id = repo_id
        self._api = api
        self.max_upload_gb = max_upload_gb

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
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 404 or type(exc).__name__ in {"RepositoryNotFoundError", "EntryNotFoundError"}:
                logger.info(
                    "HF WebDataset cache repo {} not found yet; generating shards locally",
                    self.repo_id,
                )
            else:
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
        if self.max_upload_gb is not None:
            total_bytes = sum(p.stat().st_size for p in shard_dir.rglob("*") if p.is_file())
            total_gb = total_bytes / (1024 ** 3)
            if total_gb > self.max_upload_gb:
                logger.info(
                    "HF WebDataset cache upload skipped for {} ({:.2f} GB > {:.2f} GB limit); "
                    "use `hf upload-large-folder` if you want to cache it remotely",
                    shard_dir,
                    total_gb,
                    self.max_upload_gb,
                )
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
