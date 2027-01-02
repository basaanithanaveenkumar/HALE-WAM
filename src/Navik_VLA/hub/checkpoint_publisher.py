"""Publish multi-stage HALE-WAM checkpoints, resolved configs, and metrics to HF Hub."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
from loguru import logger

DEFAULT_REPO_ID = "naveenkumarbasaanitha/hale-wam-checkpoints"
BEST_METRIC_FILE = "best_metric.json"


class CheckpointPublisher:
    """Create a Hugging Face model repository and upload stage checkpoints + YAML configs."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        private: bool = False,
        api: Any | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.private = private
        self.api = api if api is not None else HfApi()

    @staticmethod
    def is_metric_better(
        candidate: float,
        current: float | None,
        higher_is_better: bool,
    ) -> bool:
        """Return True when ``candidate`` is finite and strictly improves on ``current``."""
        if not math.isfinite(float(candidate)):
            return False
        if current is None or not math.isfinite(float(current)):
            return True
        if higher_is_better:
            return float(candidate) > float(current)
        return float(candidate) < float(current)

    def fetch_remote_best_metric(self, stage: str) -> dict[str, Any] | None:
        """Download ``<stage>/best_metric.json`` from HF Hub, or return ``None`` if absent."""
        filename = f"{stage}/{BEST_METRIC_FILE}"
        try:
            local_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=filename,
                repo_type="model",
            )
        except (EntryNotFoundError, RepositoryNotFoundError):
            return None
        raw_text = Path(local_path).read_text(encoding="utf-8")
        try:
            raw = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"remote {filename} in {self.repo_id} contains invalid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"remote {filename} in {self.repo_id} must be a JSON object")
        return raw

    @staticmethod
    def _stage_directory(src_dir: Path, dst_stage: Path) -> None:
        """Clean ``dst_stage`` and copy weights, LoRA adapters, configs, metrics, and visuals."""
        if dst_stage.exists():
            shutil.rmtree(dst_stage)
        dst_stage.mkdir(parents=True, exist_ok=True)
        for pattern in ("*.pt", "*.yaml", "*.json"):
            for file_path in sorted(src_dir.glob(pattern)):
                shutil.copy2(file_path, dst_stage / file_path.name)
        lora_dir = src_dir / "lora"
        if lora_dir.is_dir():
            shutil.copytree(lora_dir, dst_stage / "lora", dirs_exist_ok=True)
        vis_names = (
            "quadrant.gif",
            "quadrant.png",
            "rollout_model_view.gif",
            "world_model_action.gif",
            "rollout_task.gif",
            "attention_rollout.gif",
        )
        for vis_name in vis_names:
            matches = sorted(
                src_dir.rglob(vis_name),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                vis_dst = dst_stage / "vis"
                vis_dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(matches[0], vis_dst / matches[0].name)

    def publish_if_better(
        self,
        stage: str,
        stage_dir: Path,
        metric_name: str,
        metric_value: float,
        higher_is_better: bool,
        staging_dir: Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Upload ``stage_dir`` to ``<repo_id>/<stage>`` only if its metric beats HF Hub."""
        if not stage_dir.is_dir():
            raise FileNotFoundError(f"stage directory does not exist: {stage_dir}")
        if not math.isfinite(float(metric_value)):
            logger.warning("skipping HF upload for {}: non-finite {}={}", stage, metric_name, metric_value)
            return False

        remote = self.fetch_remote_best_metric(stage)
        remote_val: float | None = None
        if remote is not None:
            r_name = remote.get("metric_name")
            r_hib = remote.get("higher_is_better")
            if r_name is not None and r_name != metric_name:
                raise ValueError(
                    f"remote {stage}/{BEST_METRIC_FILE} tracks metric {r_name!r}, "
                    f"cannot compare against {metric_name!r}"
                )
            if r_hib is not None and bool(r_hib) != bool(higher_is_better):
                raise ValueError(
                    f"remote {stage}/{BEST_METRIC_FILE} has higher_is_better={r_hib!r}, "
                    f"cannot compare against higher_is_better={higher_is_better!r}"
                )
            raw_remote = remote.get("metric_value")
            if raw_remote is not None and not isinstance(raw_remote, bool):
                remote_val = float(raw_remote)
        if not self.is_metric_better(metric_value, remote_val, higher_is_better):
            logger.info(
                "HF Hub already has better/equal {} for stage {} (local={:.6f}, remote={:.6f}); skipping upload",
                metric_name,
                stage,
                float(metric_value),
                remote_val,
            )
            return False

        dst_stage = staging_dir / stage
        self._stage_directory(stage_dir, dst_stage)
        record: dict[str, Any] = {
            "stage": stage,
            "metric_name": metric_name,
            "metric_value": float(metric_value),
            "higher_is_better": bool(higher_is_better),
        }
        if extra_metadata:
            record.update(extra_metadata)
        (dst_stage / BEST_METRIC_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")

        self.api.create_repo(self.repo_id, repo_type="model", exist_ok=True, private=self.private)
        self.api.upload_folder(
            repo_id=self.repo_id,
            repo_type="model",
            folder_path=str(dst_stage),
            path_in_repo=stage,
            commit_message=f"Update {stage} best checkpoint ({metric_name}={float(metric_value):.6f})",
        )
        logger.info(
            "uploaded new best {} checkpoint to https://huggingface.co/{}/tree/main/{} ({}={:.6f}, prev={})",
            stage,
            self.repo_id,
            stage,
            metric_name,
            float(metric_value),
            remote_val,
        )
        return True

    def publish_stages(
        self,
        stage_dirs: dict[str, Path],
        staging_dir: Path,
        card_markdown: str,
        commit_message: str = "Upload multi-stage HALE-WAM checkpoints and configs",
    ) -> str:
        """Assemble stage checkpoints, YAML configs, visualizations, and model card, then push."""
        staging_dir.mkdir(parents=True, exist_ok=True)
        for stage, src_dir in stage_dirs.items():
            if not src_dir.exists():
                logger.warning("stage {} directory missing ({}), skipping", stage, src_dir)
                continue
            self._stage_directory(src_dir, staging_dir / stage)

        (staging_dir / "README.md").write_text(card_markdown, encoding="utf-8")
        self.api.create_repo(self.repo_id, repo_type="model", exist_ok=True, private=self.private)
        self.api.upload_folder(
            repo_id=self.repo_id,
            repo_type="model",
            folder_path=str(staging_dir),
            commit_message=commit_message,
        )
        url = f"https://huggingface.co/{self.repo_id}"
        logger.info("published multi-stage model repo -> {}", url)
        return url
