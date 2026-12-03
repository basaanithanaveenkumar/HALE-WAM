"""The lazy stage datasets, without network access."""

from __future__ import annotations

import json
from types import SimpleNamespace

import datasets

from Halo_VLA.dataloader.stages.hf_robot_dataset import HFRobotDataset
from Halo_VLA.dataloader.stages.post_train.local_robot_dataset import LocalRobotDataset


class _Stream:
    def take(self, count: int) -> list[dict]:
        return [{"i": i} for i in range(count)]


def test_streaming_cap_applies_when_no_maximum_is_set(monkeypatch) -> None:
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: _Stream())
    cfg = SimpleNamespace(split="train", streaming=True, max_samples_per_dataset=None)
    data = HFRobotDataset(name="x", spec={"hf_path": "a/b"}, cfg=cfg, stage="post-train", streaming_cap=7)
    assert len(data) == 7 and data[3] == {"i": 3}


def test_a_failing_source_is_empty(monkeypatch) -> None:
    def fail(*_a, **_k):
        raise OSError("offline")

    monkeypatch.setattr(datasets, "load_dataset", fail)
    cfg = SimpleNamespace(split="train", streaming=False, max_samples_per_dataset=None)
    assert len(HFRobotDataset(name="x", spec={"hf_path": "a/b"}, cfg=cfg, stage="pretrain")) == 0


def test_local_episodes_are_read_in_name_order(tmp_path) -> None:
    for name in ("b", "a"):
        (tmp_path / f"{name}.json").write_text(json.dumps({"name": name}))
    data = LocalRobotDataset(name="x", spec={}, data_root=str(tmp_path))
    assert [data[i]["name"] for i in range(len(data))] == ["a", "b"]
