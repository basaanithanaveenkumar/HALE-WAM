"""Publish the simulation data in ``outputs/data`` to a public Hugging Face dataset repo.

    python examples/hub_dataset_upload.py                 # dry run: what would be uploaded
    python examples/hub_dataset_upload.py --push          # upload data and the dataset card

Only the six dataset folders are published. ``outputs/data`` also holds things that are not data:
``frame_cache/`` (7.5 GB of decoded frames, rebuilt on the first training run), ``teachers/`` (a
Python virtualenv), ``sim_code/``, ``mujoco_menagerie/`` (a vendored checkout) and two log files.
Those stay local, and the upload filters them out by allow-pattern rather than copying 6.4 GB into
a staging folder.

The Hub paths mirror ``outputs/data``, so a download puts ``data_root: outputs/data/aloha_bimanual``
back exactly as the training configs expect. After ``--push`` the local folder can be deleted; see
``docs/hf_dataset.md`` for the streaming and restore commands.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loguru import logger

#: Folders under ``outputs/data`` that are data (everything else there is a cache or a tool).
DATASET_DIRS: tuple[str, ...] = (
    "aloha_bimanual",
    "aloha_bimanual_replay",
    "g1_humanoid",
    "g1_humanoid_replay",
    "droid_one_episode",
    "droid_one_episode_geometry",
)

#: Public repo the data lives in; the card is ``docs/hf_dataset_card.md``, uploaded as README.md.
DEFAULT_REPO_ID = "naveenkumarbasaanitha/hale-wam-data"
CARD = Path("docs/hf_dataset_card.md")


class HubDatasetUploader:
    """Uploads :data:`DATASET_DIRS` in LeRobot layout, plus the dataset card.

    Args:
        data_root: local folder that holds the dataset folders (``outputs/data``).
        repo_id: ``user/name`` of a Hugging Face dataset repo.
    """

    def __init__(self, data_root: Path, repo_id: str) -> None:
        self.data_root = data_root
        self.repo_id = repo_id

    def files(self) -> list[Path]:
        """Every file the upload includes, in a stable order."""
        found: list[Path] = []
        for name in DATASET_DIRS:
            folder = self.data_root / name
            if not folder.is_dir():
                logger.warning("{} is missing, skipping it", folder)
                continue
            found.extend(sorted(p for p in folder.rglob("*") if p.is_file()))
        return found

    def report(self) -> None:
        """Print folders, files and bytes; refuse an empty upload."""
        files = self.files()
        if not files:
            raise SystemExit(
                f"nothing to upload under {self.data_root}; run the data generator first"
            )
        total = sum(p.stat().st_size for p in files)
        logger.info("{} -> {}: {} files, {:.1f} GB", self.data_root, self.repo_id, len(files),
                    total / 1e9)
        for name in DATASET_DIRS:
            part = [p for p in files if p.relative_to(self.data_root).parts[0] == name]
            size = sum(p.stat().st_size for p in part) / 1e9
            logger.info("  {:28s} {:5d} files  {:5.2f} GB", name, len(part), size)

    def push(self, commit_message: str) -> None:
        """Create the repo if needed, upload the data folders, then the card as ``README.md``."""
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(self.repo_id, repo_type="dataset", exist_ok=True, private=False)
        logger.info("uploading the data folders (interrupted uploads resume on re-run)")
        api.upload_folder(
            repo_id=self.repo_id,
            repo_type="dataset",
            folder_path=str(self.data_root),
            allow_patterns=[f"{name}/**" for name in DATASET_DIRS],
            commit_message=commit_message,
        )
        logger.info("uploading the dataset card")
        api.upload_file(
            repo_id=self.repo_id,
            repo_type="dataset",
            path_or_fileobj=str(CARD),
            path_in_repo="README.md",
            commit_message="Add the dataset card",
        )
        logger.info("done: https://huggingface.co/datasets/{}", self.repo_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data_root", type=Path, default=Path("outputs/data"),
                        help="folder holding the dataset folders")
    parser.add_argument("--repo_id", default=DEFAULT_REPO_ID, help="Hugging Face dataset repo")
    parser.add_argument("--push", action="store_true",
                        help="upload; without it this only reports what would be uploaded")
    parser.add_argument("--commit_message",
                        default="Add ALOHA and G1 simulation data (LeRobot v2.1)")
    args = parser.parse_args()

    uploader = HubDatasetUploader(args.data_root, args.repo_id)
    uploader.report()
    if not args.push:
        logger.info("dry run: pass --push to upload")
        return
    uploader.push(args.commit_message)


if __name__ == "__main__":
    main()
