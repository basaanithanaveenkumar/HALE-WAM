"""LeRobot v3 metadata, captions, episode row loading, and pinhole intrinsics mixin."""

from __future__ import annotations

import json
import math
from typing import Any

import torch
from loguru import logger

from Navik_VLA.core.exceptions import DatasetNotFoundError

DEFAULT_EGOCENTRIC_REPO = "arete-robotics/egocentric-10k-actions-sample"


def gated_repo_message(repo_id: str) -> str:
    """Build actionable instructions when a Hugging Face dataset repo is gated."""
    return (
        f"{repo_id} is gated: run `huggingface-cli login` and accept the terms at "
        f"https://huggingface.co/datasets/{repo_id} (auto-approved), or set "
        "data.hf_stream.repo_id: arete-robotics/egocentric-10k-actions-sample"
    )


class EgocentricMetadataMixin:
    """Metadata, caption, parquet-row, and intrinsics helpers for StreamingEgocentricDataset.

    Mixed into :class:`StreamingEgocentricDataset`; relies on attributes set in ``__init__``.
    """

    @staticmethod
    def _find_video_prefix(ep_row: dict[str, Any]) -> str | None:
        if "videos/observation.images.ego/chunk_index" in ep_row:
            return "videos/observation.images.ego"
        for key in ep_row:
            if key.startswith("videos/") and key.endswith("/chunk_index"):
                return key.removesuffix("/chunk_index")
        return None

    @staticmethod
    def _parse_captions(obj: Any) -> dict[int, str]:
        """Extract ``{episode_index: instruction}`` from ``meta/captions.json``."""
        keys = ("instruction", "task", "caption", "description")

        def _extract_text(val: Any) -> str | None:
            if isinstance(val, str):
                text = val.strip()
                return text or None
            if isinstance(val, dict):
                for k in keys:
                    v = val.get(k)
                    if isinstance(v, str) and v.strip():
                        return v.strip()
            return None

        parsed: dict[int, str] = {}
        if isinstance(obj, dict):
            for raw_idx, raw_val in obj.items():
                try:
                    ep_idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                text = _extract_text(raw_val)
                if text:
                    parsed[ep_idx] = text
        elif isinstance(obj, list):
            for item in obj:
                if not isinstance(item, dict) or "episode_index" not in item:
                    continue
                try:
                    ep_idx = int(item["episode_index"])
                except (TypeError, ValueError):
                    continue
                text = _extract_text(item)
                if text:
                    parsed[ep_idx] = text
        return parsed

    def _episode_instruction(
        self,
        ep: dict[str, Any],
        ep_rows: list[dict[str, Any]],
        task_lookup: dict[int, str],
    ) -> str | None:
        """Resolve an episode's language instruction, or ``None`` if absent."""
        captions = getattr(self, "_captions", {})
        ep_idx = ep.get("episode_index")
        if ep_idx is not None:
            cap = captions.get(int(ep_idx))
            if isinstance(cap, str) and cap.strip():
                return cap.strip()
        raw_tasks = ep.get("tasks")
        if isinstance(raw_tasks, (list, tuple)) and raw_tasks:
            first = raw_tasks[0]
            if isinstance(first, str) and first.strip():
                return first.strip()
        if ep_rows and ep_rows[0].get("task_index") is not None:
            looked = task_lookup.get(int(ep_rows[0]["task_index"]))
            if isinstance(looked, str) and looked.strip():
                return looked.strip()
        return None

    def _load_lerobot_v3_metadata(
        self, repo_files: list[str]
    ) -> tuple[list[str], dict[int, str], list[dict[str, Any]]]:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        try:
            from huggingface_hub.errors import GatedRepoError
        except ImportError:
            from huggingface_hub.utils import GatedRepoError

        ep_files = sorted(
            f for f in repo_files if f.startswith("meta/episodes/") and f.endswith(".parquet")
        )
        try:
            if "meta/info.json" in repo_files:
                try:
                    info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
                    with open(info_path) as fh:
                        info = json.load(fh)
                    if info.get("fps") is not None:
                        self._fps = float(info["fps"])
                    features = info.get("features") or {}
                    self._has_intrinsics_column = "observation.intrinsics" in features
                    ego_shape = (features.get("observation.images.ego") or {}).get("shape")
                    if (
                        isinstance(ego_shape, (list, tuple))
                        and len(ego_shape) == 3
                        and int(ego_shape[2]) in (1, 3, 4)
                    ):
                        self._video_hw = (int(ego_shape[0]), int(ego_shape[1]))
                        self._video_hw_from_meta = True
                except GatedRepoError:
                    raise
                except Exception as exc:
                    logger.debug("could not read fps from meta/info.json for {}: {}", self.repo_id, exc)
            if "meta/captions.json" in repo_files:
                try:
                    cap_path = hf_hub_download(self.repo_id, "meta/captions.json", repo_type="dataset")
                    with open(cap_path) as fh:
                        self._captions = self._parse_captions(json.load(fh))
                except GatedRepoError:
                    raise
                except Exception as exc:
                    logger.debug("could not read meta/captions.json for {}: {}", self.repo_id, exc)
            task_lookup: dict[int, str] = {}
            if "meta/tasks.parquet" in repo_files:
                tbl = pq.read_table(hf_hub_download(self.repo_id, "meta/tasks.parquet", repo_type="dataset"))
                for row in tbl.to_pylist():
                    idx = row.get("task_index")
                    text = row.get("task") or row.get("__index_level_0__")
                    if idx is not None and text:
                        task_lookup[int(idx)] = str(text)

            episodes: list[dict[str, Any]] = []
            for ep_file in ep_files:
                ep_tbl = pq.read_table(hf_hub_download(self.repo_id, ep_file, repo_type="dataset"))
                episodes.extend(ep_tbl.to_pylist())
        except GatedRepoError as exc:
            raise DatasetNotFoundError(gated_repo_message(self.repo_id)) from exc
        return ep_files, task_lookup, episodes

    def _load_episode_rows(
        self,
        data_rel_path: str,
        cache: dict[str, dict[int, list[dict[str, Any]]]],
    ) -> dict[int, list[dict[str, Any]]]:
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        if data_rel_path in cache:
            return cache[data_rel_path]
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))

        local = hf_hub_download(self.repo_id, data_rel_path, repo_type="dataset")
        want_cols = [
            col
            for col in (
                "episode_index",
                "frame_index",
                "task_index",
                "action",
                "observation.hands.ee",
                "observation.hands.valid",
                "observation.state",
                "observation.intrinsics",
            )
            if col in pq.read_schema(local).names
        ]
        table = pq.read_table(local, columns=want_cols)
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in table.to_pylist():
            grouped.setdefault(int(row["episode_index"]), []).append(row)
        for rows in grouped.values():
            rows.sort(key=lambda r: int(r.get("frame_index", 0)))
        cache[data_rel_path] = grouped
        return grouped

    def has_dataset_intrinsics(self) -> bool:
        """Return ``True`` when the dataset's ``meta/info.json`` declares ``observation.intrinsics``."""
        cached = getattr(self, "_has_intrinsics_column", None)
        if cached is not None:
            return bool(cached)
        from huggingface_hub import hf_hub_download

        try:
            from huggingface_hub.errors import GatedRepoError
        except ImportError:
            from huggingface_hub.utils import GatedRepoError

        try:
            info_path = hf_hub_download(self.repo_id, "meta/info.json", repo_type="dataset")
            with open(info_path) as fh:
                info = json.load(fh)
            features = info.get("features") or {}
            has_col = "observation.intrinsics" in features
            if info.get("fps") is not None:
                self._fps = float(info["fps"])
            ego_shape = (features.get("observation.images.ego") or {}).get("shape")
            if (
                isinstance(ego_shape, (list, tuple))
                and len(ego_shape) == 3
                and int(ego_shape[2]) in (1, 3, 4)
            ):
                self._video_hw = (int(ego_shape[0]), int(ego_shape[1]))
                self._video_hw_from_meta = True
            self._has_intrinsics_column = has_col
            return has_col
        except GatedRepoError as exc:
            raise DatasetNotFoundError(gated_repo_message(self.repo_id)) from exc
        except Exception as exc:
            logger.debug("could not inspect observation.intrinsics in {}: {}", self.repo_id, exc)
            self._has_intrinsics_column = False
            return False

    def _intrinsics_from_rows(
        self, ep_rows: list[dict[str, Any]], indices: list[int]
    ) -> dict[str, torch.Tensor] | None:
        """Build rescaled ``3x3`` pinhole intrinsics and identity ``cam_to_ego`` from dataset rows."""
        orig_h, orig_w = getattr(self, "_video_hw", (360, 640))
        if orig_h <= 0 or orig_w <= 0:
            return None
        sx = float(self.cfg.img_size) / float(orig_w)
        sy = float(self.cfg.img_size) / float(orig_h)
        k_list: list[torch.Tensor] = []
        for idx in indices:
            raw = ep_rows[idx].get("observation.intrinsics")
            if raw is None or len(raw) < 4:
                return None
            fx, fy, cx, cy = float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])
            if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0):
                return None
            k_list.append(
                torch.tensor(
                    [
                        [fx * sx, 0.0, cx * sx],
                        [0.0, fy * sy, cy * sy],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=torch.float32,
                )
            )
        intrinsics = torch.stack(k_list, dim=0)
        cam_to_ego = torch.eye(4, dtype=torch.float32).unsqueeze(0).expand(len(indices), 4, 4).clone()
        return {"intrinsics": intrinsics, "cam_to_ego": cam_to_ego}
