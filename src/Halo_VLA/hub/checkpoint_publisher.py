"""Publish multi-stage HALE-WAM checkpoints, resolved configs, and metrics to HF Hub."""

from __future__ import annotations

import shutil
from pathlib import Path

from huggingface_hub import HfApi
from loguru import logger


class CheckpointPublisher:
    """Create a Hugging Face model repository and upload stage checkpoints + YAML configs."""

    def __init__(self, repo_id: str, private: bool = False) -> None:
        self.repo_id = repo_id
        self.private = private
        self.api = HfApi()

    def publish_stages(
        self,
        stage_dirs: dict[str, Path],
        staging_dir: Path,
        card_markdown: str,
        commit_message: str = "Upload multi-stage HALE-WAM TPVFormer checkpoints and configs",
    ) -> str:
        """Assemble stage checkpoints, YAML configs, visualizations, and model card, then push."""
        staging_dir.mkdir(parents=True, exist_ok=True)
        for stage, src_dir in stage_dirs.items():
            if not src_dir.exists():
                logger.warning("stage {} directory missing ({}), skipping", stage, src_dir)
                continue
            dst_stage = staging_dir / stage
            dst_stage.mkdir(parents=True, exist_ok=True)
            for pattern in ("*.pt", "*.yaml", "*.json"):
                for file_path in sorted(src_dir.glob(pattern)):
                    shutil.copy2(file_path, dst_stage / file_path.name)
            for vis_name in ("quadrant.gif", "quadrant.png", "rollout_model_view.gif", "rollout_task.gif"):
                for found in sorted(src_dir.rglob(vis_name)):
                    vis_dst = dst_stage / "vis"
                    vis_dst.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(found, vis_dst / found.name)
                    break

        (staging_dir / "README.md").write_text(card_markdown)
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
