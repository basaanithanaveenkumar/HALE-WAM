"""Unit tests for RobotStreamingBuilder archive extraction and partitioning."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

from Navik_VLA.data.generation.streaming_builder import RobotStreamingBuilder


def test_partition_episodes_counts() -> None:
    builder = RobotStreamingBuilder(robot="aloha")

    p1 = builder._partition_episodes(1)
    assert p1 == {"pretrain": [0], "midtrain": [0], "finetune": [0]}

    p2 = builder._partition_episodes(2)
    assert p2 == {"pretrain": [0], "midtrain": [1], "finetune": [1]}

    p10 = builder._partition_episodes(10)
    assert len(p10["pretrain"]) == 6
    assert len(p10["midtrain"]) == 2
    assert len(p10["finetune"]) == 2
    assert p10["pretrain"] + p10["midtrain"] + p10["finetune"] == list(range(10))


def test_extract_archives_supports_zip_and_tar_gz(tmp_path: Path) -> None:
    archive_dir = tmp_path / "archives"
    extract_dir = tmp_path / "extracted"
    archive_dir.mkdir()

    zip_path = archive_dir / "aloha_part.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("zip_ep/state.json", "{}")

    tar_path = archive_dir / "g1_part.tar.gz"
    payload = b'{"ok": true}'
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo(name="tar_ep/state.json")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    out_dirs = RobotStreamingBuilder.extract_archives(archive_dir, extract_dir)
    assert len(out_dirs) == 2
    assert (extract_dir / "aloha_part" / "zip_ep" / "state.json").exists()
    assert (extract_dir / "g1_part" / "tar_ep" / "state.json").read_bytes() == payload
