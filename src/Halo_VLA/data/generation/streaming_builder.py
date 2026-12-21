"""Build per-robot Hugging Face streaming Parquet datasets from LeRobot / tar exports."""

from __future__ import annotations

import io
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger
from PIL import Image


class RobotStreamingBuilder:
    """Convert a robot's LeRobot folder (or ``.tar`` archive) into streamable Parquet shards.

    Each row stores one frame together with its robot state, action, task prompt, optional
    discrete action tokens, and JPEG-compressed camera bytes so ``datasets.load_dataset(...,
    streaming=True)`` yields full multimodal episodes with zero upfront video download.

    Episodes are deterministically partitioned into ``pretrain`` (60%), ``midtrain`` (25%),
    and ``finetune`` (15%) splits (with small datasets guaranteed at least 1 episode per split).
    """

    SPLIT_RATIOS: tuple[tuple[str, float], ...] = (
        ("pretrain", 0.60),
        ("midtrain", 0.25),
        ("finetune", 0.15),
    )

    def __init__(
        self,
        robot: str,
        image_size: int = 224,
        jpeg_quality: int = 90,
        camera: str = "observation.images.exterior_image_1_left",
        max_rows_per_shard: int = 4000,
    ) -> None:
        self.robot = robot
        self.image_size = image_size
        self.jpeg_quality = jpeg_quality
        self.camera = camera
        self.max_rows_per_shard = max_rows_per_shard

    @staticmethod
    def extract_archives(source_dir: Path, target_dir: Path) -> list[Path]:
        """Extract any ``.zip``, ``.tar``, ``.tar.gz``, ``.tgz``, ``.bz2``, or ``.xz`` archives."""
        extracted: list[Path] = []
        if not source_dir.exists():
            return extracted
        target_dir.mkdir(parents=True, exist_ok=True)
        for archive in sorted(source_dir.rglob("*")):
            if not archive.is_file():
                continue
            if archive.suffix == ".zip":
                dest = target_dir / archive.stem
                dest.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(archive, "r") as zf:
                    zf.extractall(dest)
                extracted.append(dest)
                logger.info("extracted zip {} -> {}", archive, dest)
            elif archive.suffix in {".tar", ".gz", ".tgz", ".bz2", ".xz"} and (
                archive.suffix == ".tar" or ".tar" in archive.name or archive.suffix == ".tgz"
            ):
                dest = target_dir / archive.stem.removesuffix(".tar")
                dest.mkdir(parents=True, exist_ok=True)
                with tarfile.open(archive, "r:*") as tf:
                    tf.extractall(dest, filter="data")
                extracted.append(dest)
                logger.info("extracted tar {} -> {}", archive, dest)
        return extracted

    @classmethod
    def extract_tar_archives(cls, source_dir: Path, target_dir: Path) -> list[Path]:
        """Alias for :meth:`extract_archives`."""
        return cls.extract_archives(source_dir, target_dir)

    def build_splits(self, lerobot_root: Path, output_dir: Path) -> dict[str, list[Path]]:
        """Convert ``lerobot_root`` into ``output_dir/data/{pretrain,midtrain,finetune}-*.parquet``."""
        episodes = self._read_episodes(lerobot_root)
        tasks = self._read_tasks(lerobot_root)
        if not episodes:
            raise FileNotFoundError(f"no episodes found under {lerobot_root}")

        split_assignments = self._partition_episodes(len(episodes))
        data_dir = output_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        written: dict[str, list[Path]] = {}
        for split_name, ep_indices in split_assignments.items():
            rows: list[dict[str, Any]] = []
            shard_paths: list[Path] = []
            shard_idx = 0
            for idx in ep_indices:
                ep = episodes[idx]
                rows.extend(self._episode_rows(lerobot_root, ep, tasks, split_name))
                while len(rows) >= self.max_rows_per_shard:
                    chunk = rows[: self.max_rows_per_shard]
                    rows = rows[self.max_rows_per_shard :]
                    path = data_dir / f"{split_name}-{shard_idx:05d}.parquet"
                    self._write_parquet(chunk, path)
                    shard_paths.append(path)
                    shard_idx += 1
            if rows or not shard_paths:
                path = data_dir / f"{split_name}-{shard_idx:05d}.parquet"
                self._write_parquet(rows, path)
                shard_paths.append(path)
            written[split_name] = shard_paths
            logger.info("{}: wrote {} shard(s) for split '{}'", self.robot, len(shard_paths), split_name)
        return written

    def _partition_episodes(self, total: int) -> dict[str, list[int]]:
        if total == 1:
            return {"pretrain": [0], "midtrain": [0], "finetune": [0]}
        if total == 2:
            return {"pretrain": [0], "midtrain": [1], "finetune": [1]}
        n_pre = max(1, int(round(total * self.SPLIT_RATIOS[0][1])))
        n_mid = max(1, int(round(total * self.SPLIT_RATIOS[1][1])))
        if n_pre + n_mid >= total:
            n_pre = max(1, total - 2)
            n_mid = 1
        indices = list(range(total))
        return {
            "pretrain": indices[:n_pre],
            "midtrain": indices[n_pre : n_pre + n_mid],
            "finetune": indices[n_pre + n_mid :],
        }

    @staticmethod
    def _read_episodes(root: Path) -> list[dict[str, Any]]:
        ep_file = root / "meta" / "episodes.jsonl"
        if ep_file.is_file():
            eps = [json.loads(line) for line in ep_file.read_text().splitlines() if line.strip()]
            existing = []
            for ep in eps:
                ep_idx = int(ep["episode_index"])
                chunk = f"chunk-{ep_idx // 1000:03d}"
                pq_path = ep.get("data_path") or (root / "data" / chunk / f"episode_{ep_idx:06d}.parquet")
                if Path(pq_path).is_file():
                    existing.append(ep)
            if existing:
                return existing
        parquets = sorted((root / "data").rglob("*.parquet"))
        return [{"episode_index": i, "data_path": p} for i, p in enumerate(parquets)]

    @staticmethod
    def _read_tasks(root: Path) -> dict[int, str]:
        task_file = root / "meta" / "tasks.jsonl"
        mapping: dict[int, str] = {}
        if not task_file.is_file():
            return mapping
        for line in task_file.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "task_index" in row and "task" in row:
                mapping[int(row["task_index"])] = str(row["task"])
        return mapping

    def _episode_rows(
        self,
        root: Path,
        ep: dict[str, Any],
        tasks: dict[int, str],
        stage: str,
    ) -> list[dict[str, Any]]:
        ep_idx = int(ep["episode_index"])
        chunk = f"chunk-{ep_idx // 1000:03d}"
        pq_path = ep.get("data_path") or (root / "data" / chunk / f"episode_{ep_idx:06d}.parquet")
        pq_path = Path(pq_path)
        if not pq_path.is_file():
            return []
        table = pq.read_table(pq_path)
        cols = table.to_pydict()
        n_rows = table.num_rows

        states = cols.get("observation.state", [[0.0]] * n_rows)
        actions = cols.get("action", [[0.0]] * n_rows)
        timestamps = cols.get("timestamp", [float(i) for i in range(n_rows)])
        task_indices = cols.get("task_index", [0] * n_rows)
        ep_tasks = ep.get("tasks") or []
        fallback_task = ep_tasks[0] if ep_tasks else "robot manipulation"

        tok_path = root / "action_tokens" / chunk / f"episode_{ep_idx:06d}.npy"
        tok_arr = np.load(tok_path) if tok_path.is_file() else None

        vid_path = root / "videos" / chunk / self.camera / f"episode_{ep_idx:06d}.mp4"
        frames = self._decode_video_jpegs(vid_path, n_rows)

        rows: list[dict[str, Any]] = []
        for i in range(n_rows):
            t_idx = int(task_indices[i]) if i < len(task_indices) else 0
            task_str = tasks.get(t_idx, fallback_task)
            act_tok = tok_arr[i].astype(np.int32).tolist() if tok_arr is not None and i < len(tok_arr) else []
            rows.append(
                {
                    "robot": self.robot,
                    "stage": stage,
                    "episode_index": ep_idx,
                    "frame_index": i,
                    "timestamp": float(timestamps[i]),
                    "task": task_str,
                    "observation_state": [float(v) for v in states[i]],
                    "action": [float(v) for v in actions[i]],
                    "action_tokens": act_tok,
                    "image_jpeg": frames[i],
                }
            )
        return rows

    def _decode_video_jpegs(self, video_path: Path, expected: int) -> list[bytes]:
        if not video_path.is_file():
            blank = Image.new("RGB", (self.image_size, self.image_size), color=(0, 0, 0))
            buf = io.BytesIO()
            blank.save(buf, format="JPEG", quality=self.jpeg_quality)
            raw = buf.getvalue()
            return [raw] * expected

        out: list[bytes] = []
        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            for packet in container.demux(stream):
                for frame in packet.decode():
                    img = frame.to_image().convert("RGB").resize(
                        (self.image_size, self.image_size), Image.Resampling.BILINEAR
                    )
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=self.jpeg_quality)
                    out.append(buf.getvalue())
                    if len(out) >= expected:
                        return out
        while len(out) < expected:
            out.append(out[-1] if out else b"")
        return out

    @staticmethod
    def _write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
        schema = pa.schema(
            [
                ("robot", pa.string()),
                ("stage", pa.string()),
                ("episode_index", pa.int64()),
                ("frame_index", pa.int64()),
                ("timestamp", pa.float32()),
                ("task", pa.string()),
                ("observation_state", pa.list_(pa.float32())),
                ("action", pa.list_(pa.float32())),
                ("action_tokens", pa.list_(pa.int32())),
                ("image_jpeg", pa.binary()),
            ]
        )
        table = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(table, path, compression="zstd")
