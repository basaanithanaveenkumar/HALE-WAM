"""Offline unit tests for action-labeled LeRobot v3.0 & legacy egocentric streaming."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from Navik_VLA.core.config.tokens import get_token
from Navik_VLA.data.datasets.eo_dataset import eo_collate_fn
from Navik_VLA.data.datasets.hf_streaming.egocentric_dataset import StreamingEgocentricDataset
from Navik_VLA.data.datasets.hf_streaming.hf_streaming_config import HFStreamingConfig


class _DummyTokenizer:
    pad_token_id = 0
    pad_token = "<pad>"
    eos_token = "</s>"

    def __init__(self) -> None:
        self._vocab = {
            "<pad>": 0,
            "</s>": 1,
            "<image>": 2,
            "<state>": 3,
            "<halo_action>": 4,
            "<halo_world_video>": 5,
        }
        self._next = 10

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(self, payload: dict[str, list[str]]) -> int:
        added = 0
        for tok in payload.get("additional_special_tokens", []):
            if tok not in self._vocab:
                self._vocab[tok] = self._next
                self._next += 1
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str | list[str]) -> int | list[int]:
        if isinstance(tok, list):
            return [self.convert_tokens_to_ids(t) for t in tok]
        if tok not in self._vocab:
            self._vocab[tok] = self._next
            self._next += 1
        return self._vocab[tok]

    def __call__(self, text: str, truncation: bool = True, max_length: int = 256, return_tensors: str | None = "pt", **kwargs):
        ids: list[int] = []
        for word in text.replace("\n", " ").split():
            if word.startswith("<") and ">" in word:
                # Split contiguous special tags such as <halo_world_video><halo_world_video>
                buf = word
                while "<" in buf and ">" in buf:
                    s = buf.index("<")
                    e = buf.index(">", s) + 1
                    tag = buf[s:e]
                    ids.append(self.convert_tokens_to_ids(tag))
                    buf = buf[e:]
            else:
                ids.append(self.convert_tokens_to_ids(word))
        ids = ids[:max_length]
        if return_tensors == "pt":
            tensor = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": tensor, "attention_mask": torch.ones_like(tensor)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _write_lerobot_v3_egocentric_fixture(root: Path, *, num_frames: int = 24, fps: int = 12) -> None:
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "observation.images.ego" / "chunk-000").mkdir(parents=True)

    tasks_tbl = pa.table({"task_index": [0], "task": ["pick up glue gun and press tag"]})
    pq.write_table(tasks_tbl, root / "meta" / "tasks.parquet")

    ep_tbl = pa.table(
        {
            "episode_index": [0],
            "tasks": [["pick up glue gun and press tag"]],
            "length": [num_frames],
            "data/chunk_index": [0],
            "data/file_index": [0],
            "dataset_from_index": [0],
            "dataset_to_index": [num_frames],
            "videos/observation.images.ego/chunk_index": [0],
            "videos/observation.images.ego/file_index": [0],
            "videos/observation.images.ego/from_timestamp": [0.0],
            "videos/observation.images.ego/to_timestamp": [float(num_frames) / fps],
        }
    )
    pq.write_table(ep_tbl, root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")

    actions = [
        [float(i + 1) * 0.01 + float(d) * 0.001 for d in range(20)] for i in range(num_frames)
    ]
    ee_states = [
        [float(i) * 0.02 + float(d) * 0.001 for d in range(20)] for i in range(num_frames)
    ]
    data_tbl = pa.table(
        {
            "observation.hands.ee": pa.array(ee_states, type=pa.list_(pa.float32(), 20)),
            "action": pa.array(actions, type=pa.list_(pa.float32(), 20)),
            "timestamp": [float(i) / fps for i in range(num_frames)],
            "frame_index": list(range(num_frames)),
            "episode_index": [0] * num_frames,
            "index": list(range(num_frames)),
            "task_index": [0] * num_frames,
        }
    )
    pq.write_table(data_tbl, root / "data" / "chunk-000" / "file-000.parquet")

    mp4_path = root / "videos" / "observation.images.ego" / "chunk-000" / "file-000.mp4"
    with av.open(str(mp4_path), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            arr = np.full((64, 64, 3), fill_value=(i * 10) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def test_egocentric_lerobot_v3_yields_actions_and_action_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_lerobot_v3_egocentric_fixture(tmp_path)
    repo_files = [
        str(p.relative_to(tmp_path)) for p in sorted(tmp_path.rglob("*")) if p.is_file()
    ]

    class _FakeHfApi:
        def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return repo_files

    monkeypatch.setattr("huggingface_hub.HfApi", _FakeHfApi)
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda repo_id, filename, repo_type="dataset", **_: str(tmp_path / filename),
    )

    tok = _DummyTokenizer()
    cfg = HFStreamingConfig(
        repo_id="arete-robotics/egocentric-10k-actions-sample",
        img_size=32,
        max_seq_len=512,
        action_dim=20,
        state_dim=20,
        num_sample_frames=3,
        num_predict_frames=2,
        frame_stride=2,
        action_horizon=8,
        all_moments=False,
        max_samples=2,
        action_tokens=True,
        action_token_bins=16,
    )
    ds = StreamingEgocentricDataset(cfg, tokenizer=tok, egocentric_config="default")
    samples = list(ds)
    assert len(samples) >= 1
    sample = samples[0]

    assert sample["actions"].shape == (8, 20)
    assert sample["action_mask"].shape == (8,)
    assert sample["action_mask"].sum().item() > 0
    assert sample["actions"].abs().sum().item() > 0
    assert sample["states"].shape == (1, 20)
    assert sample["state_mask"].sum().item() == 1
    assert sample["images"].shape == (3, 3, 32, 32)
    assert sample["future_frames"].shape == (2, 3, 32, 32)

    action_tok_id = tok.convert_tokens_to_ids(get_token("action_token"))
    assert (sample["input_ids"] == action_tok_id).sum().item() >= 1

    batch = eo_collate_fn([sample])
    assert batch["actions"].shape == (1, 8, 20)
    assert batch["action_mask"].sum().item() > 0
