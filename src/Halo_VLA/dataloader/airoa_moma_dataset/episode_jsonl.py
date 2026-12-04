"""Write ``episodes.jsonl`` for a local AIRoA MoMa clone from its videos and parquet metadata."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from loguru import logger


def find_video_files(data_root: Path, camera: str) -> dict[int, Path]:
    """
    Return a mapping  episode_index -> absolute video path.

    The actual on-disk layout is:
        <data_root>/videos/observation.image.<camera>/chunk-XXX/file-NNN.mp4

    The HF parquet assigns episode_index sequentially across chunks:
        chunk-000 holds episode indices 0 .. 999  (file-000 .. file-999)
        chunk-001 holds episode indices 1000..1999
        ...
    So  episode_index = chunk * episodes_per_chunk + file_number
    where episodes_per_chunk = 1000 (HF convention).
    """
    EPISODES_PER_CHUNK = 1000
    videos_root = data_root / "videos" / f"observation.image.{camera}"

    if not videos_root.is_dir():
        logger.warning(f"Camera directory not found: {videos_root}")
        return {}

    ep_to_path: dict[int, Path] = {}
    chunk_dirs = sorted(videos_root.glob("chunk-*"))
    if not chunk_dirs:
        logger.warning(f"No chunk-* directories under {videos_root}")
        return {}

    # Video files are laid out as chunk-*/file-*.mp4; rebuild each episode index from both numbers.
    for chunk_dir in chunk_dirs:
        m = re.search(r"chunk-(\d+)", chunk_dir.name)
        if not m:
            continue
        chunk_idx = int(m.group(1))
        for mp4 in sorted(chunk_dir.glob("file-*.mp4")):
            fm = re.search(r"file-(\d+)", mp4.stem)
            if not fm:
                continue
            file_num = int(fm.group(1))
            ep_idx = chunk_idx * EPISODES_PER_CHUNK + file_num
            ep_to_path[ep_idx] = mp4

    return ep_to_path


def load_parquet_episodes(data_root: Path) -> list[dict]:
    """Read all meta/episodes/**/*.parquet and return list of row dicts."""
    try:
        import pandas as pd
    except ImportError:
        logger.error("pandas is required: pip install pandas pyarrow")
        sys.exit(1)

    ep_dir = data_root / "meta" / "episodes"
    if not ep_dir.is_dir():
        logger.warning(f"No meta/episodes directory found at {ep_dir}")
        return []

    # Read all parquet files and join them into one table.
    frames = []
    for pq in sorted(ep_dir.rglob("*.parquet")):
        df = pd.read_parquet(pq)
        frames.append(df)

    if not frames:
        logger.warning("No parquet files found under meta/episodes/")
        return []

    import pandas as pd
    combined = pd.concat(frames, ignore_index=True)

    # Normalise column names to snake_case
    combined.columns = [c.lower().replace(" ", "_") for c in combined.columns]

    rows = []
    for _, row in combined.iterrows():
        rows.append(row.to_dict())
    return rows


def build_jsonl(
    data_root: Path,
    camera: str,
    out_path: Path,
    overwrite: bool = True,
) -> int:
    """Build and write episodes.jsonl.  Returns number of episodes written."""
    # 1. Video files on disk and episode rows from the metadata.
    ep_to_path = find_video_files(data_root, camera)
    logger.info(f"Found {len(ep_to_path)} video files for camera='{camera}'")

    parquet_rows = load_parquet_episodes(data_root)
    logger.info(f"Loaded {len(parquet_rows)} episode rows from parquet metadata")

    # 2. Index the metadata rows by episode.
    parquet_by_idx: dict[int, dict] = {}
    for row in parquet_rows:
        # Common column names in HF lerobot datasets
        idx = int(
            row.get("episode_index", row.get("episode_id", row.get("index", -1)))
        )
        if idx >= 0:
            parquet_by_idx[idx] = row

    written = 0
    records = []

    # Use the union of video files and parquet rows
    all_indices = sorted(set(ep_to_path.keys()) | set(parquet_by_idx.keys()))

    # 3. One record per episode that has a video.
    for ep_idx in all_indices:
        vid = ep_to_path.get(ep_idx)
        if vid is None:
            # Have parquet metadata but no video - skip
            continue

        meta = dict(parquet_by_idx.get(ep_idx, {}))

        # Mandatory fields the dataloader reads
        meta["episode_index"] = ep_idx

        # video_path relative to data_root (so the dataloader can reconstruct it)
        meta["video_rel_path"] = str(vid.relative_to(data_root))

        # length: prefer parquet value, fall back to 0 (loader handles missing)
        if "length" not in meta or meta["length"] is None:
            meta["length"] = 0

        # tasks / short_horizon_task
        if "tasks" not in meta:
            meta["tasks"] = meta.get("task", None)
        if isinstance(meta.get("tasks"), str):
            meta["tasks"] = [meta["tasks"]]

        # 4. Convert numpy values and NaN into plain JSON values.
        clean: dict = {}
        for k, v in meta.items():
            if hasattr(v, "item"):           # numpy scalar
                v = v.item()
            elif hasattr(v, "tolist"):       # numpy array
                v = v.tolist()
            elif isinstance(v, float) and (v != v):  # NaN
                v = None
            clean[k] = v

        records.append(clean)
        written += 1

    # 5. Write the file.
    if out_path.exists() and not overwrite:
        logger.warning(f"{out_path} already exists; use --overwrite to replace it.")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logger.info(f"Wrote {written} episodes → {out_path}")
    return written
