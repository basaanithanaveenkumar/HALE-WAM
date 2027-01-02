"""Extract tar / LeRobot robot datasets and push public HF streaming datasets per robot."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from loguru import logger

from Navik_VLA.data.generation.streaming_builder import RobotStreamingBuilder

SOURCE_REPO = "naveenkumarbasaanitha/hale-wam-data"

ROBOT_SPECS: dict[str, dict[str, str]] = {
    "aloha": {
        "subdir": "aloha_bimanual",
        "repo_id": "naveenkumarbasaanitha/hale-wam-aloha",
        "title": "HALE-WAM ALOHA Bimanual Streaming Dataset",
        "desc": "140 scripted + bimanual manipulation episodes for the ALOHA robot (14-DoF), partitioned into pretrain, midtrain, and finetune streaming Parquet splits.",
    },
    "g1": {
        "subdir": "g1_humanoid",
        "repo_id": "naveenkumarbasaanitha/hale-wam-g1",
        "title": "HALE-WAM Unitree G1 Streaming Dataset",
        "desc": "90 humanoid bimanual manipulation episodes for the Unitree G1 robot (29-DoF), partitioned into pretrain, midtrain, and finetune streaming Parquet splits.",
    },
    "droid": {
        "subdir": "droid_one_episode",
        "repo_id": "naveenkumarbasaanitha/hale-wam-droid",
        "title": "HALE-WAM DROID Streaming Dataset",
        "desc": "Franka DROID demonstration episodes partitioned into pretrain, midtrain, and finetune streaming Parquet splits.",
    },
}


class DatasetPublisher:
    """Build and upload per-robot Parquet streaming splits and dataset cards."""

    def __init__(self, source_repo: str = SOURCE_REPO) -> None:
        self.source_repo = source_repo

    @staticmethod
    def write_card(out_dir: Path, spec: dict[str, str]) -> Path:
        """Write a HF dataset card YAML header exposing pretrain/midtrain/finetune splits."""
        out_dir.mkdir(parents=True, exist_ok=True)
        card = (
            "---\nlicense: mit\ntask_categories:\n- robotics\ntags:\n"
            "- hale-wam\n- vla\n- streaming\n- robotics\nconfigs:\n"
            "- config_name: default\n  data_files:\n"
            "  - split: pretrain\n    path: \"data/pretrain-*.parquet\"\n"
            "  - split: midtrain\n    path: \"data/midtrain-*.parquet\"\n"
            "  - split: finetune\n    path: \"data/finetune-*.parquet\"\n---\n\n"
            f"# {spec['title']}\n\n{spec['desc']}\n"
        )
        readme = out_dir / "README.md"
        readme.write_text(card)
        return readme

    def publish(
        self,
        work_dir: Path,
        robots: list[str] | None = None,
        tar_dir: Path | None = None,
        push: bool = False,
        card_only: bool = False,
    ) -> None:
        """Build local Parquet splits and optionally push them to Hugging Face Hub."""
        selected = robots or list(ROBOT_SPECS.keys())
        api = HfApi() if (push or card_only) else None
        if card_only and api is not None:
            for robot in selected:
                spec = ROBOT_SPECS[robot]
                readme = self.write_card(work_dir / f"hale-wam-{robot}", spec)
                api.create_repo(spec["repo_id"], repo_type="dataset", exist_ok=True, private=False)
                api.upload_file(
                    path_or_fileobj=str(readme),
                    path_in_repo="README.md",
                    repo_id=spec["repo_id"],
                    repo_type="dataset",
                    commit_message=f"Update dataset card splits config for {robot}",
                )
                logger.info("updated card for {}", spec["repo_id"])
            return

        raw_dir = work_dir / "raw"
        if tar_dir is not None:
            RobotStreamingBuilder.extract_tar_archives(tar_dir, raw_dir)
        allow = [f"{ROBOT_SPECS[r]['subdir']}/**" for r in selected]
        snapshot_download(
            repo_id=self.source_repo,
            repo_type="dataset",
            local_dir=str(raw_dir),
            allow_patterns=allow,
        )
        for robot in selected:
            spec = ROBOT_SPECS[robot]
            out_dir = work_dir / f"hale-wam-{robot}"
            RobotStreamingBuilder(robot=robot).build_splits(raw_dir / spec["subdir"], out_dir)
            self.write_card(out_dir, spec)
            if api is not None:
                api.create_repo(spec["repo_id"], repo_type="dataset", exist_ok=True, private=False)
                api.upload_folder(
                    repo_id=spec["repo_id"],
                    repo_type="dataset",
                    folder_path=str(out_dir),
                    commit_message=f"Publish {robot} streaming pretrain/midtrain/finetune Parquet splits",
                )
                logger.info("uploaded {}", spec["repo_id"])
