"""Unit tests for ``Navik_VLA.training.cuda_stream_prefetcher.CUDAStreamPrefetcher``."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from Navik_VLA.training.cuda_stream_prefetcher import CUDAStreamPrefetcher


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed ``torch.Tensor`` subclass masquerading as a CUDA tensor for unit tests."""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _FakeCudaTensor:
        tensor = torch.Tensor._make_subclass(cls, data.detach().clone(), False)
        tensor.recorded_streams = []
        return tensor

    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", 0)

    def record_stream(self, stream: Any) -> None:
        self.recorded_streams.append(stream)


class _SpyHostTensor(torch.Tensor):
    """Host ``torch.Tensor`` subclass recording ``.to(...)`` calls and returning ``_FakeCudaTensor``."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, move_calls: list[dict[str, Any]]) -> _SpyHostTensor:
        tensor = torch.Tensor._make_subclass(cls, data.detach().clone(), False)
        tensor._move_calls = move_calls
        return tensor

    def to(self, *args: Any, **kwargs: Any) -> _FakeCudaTensor:
        self._move_calls.append({"args": args, "kwargs": kwargs})
        return _FakeCudaTensor(self)


def test_normal_iteration_preserves_values_shapes_dtypes_and_order() -> None:
    """Iterating over multiple batches on CPU preserves exact values, shapes, dtypes, and order."""
    batches = [
        torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
        torch.tensor([[5, 6, 7]], dtype=torch.int64),
        torch.tensor([True, False, True], dtype=torch.bool),
    ]
    prefetcher = CUDAStreamPrefetcher(batches, torch.device("cpu"))

    yielded = list(prefetcher)

    assert len(yielded) == len(batches)
    for got, expected in zip(yielded, batches):
        assert isinstance(got, torch.Tensor)
        assert got.device.type == "cpu"
        assert got.shape == expected.shape
        assert got.dtype == expected.dtype
        assert torch.equal(got, expected)


def test_nested_containers_and_nontensor_passthrough() -> None:
    """Nested dicts, lists, tuples, and non-tensor values pass through with structure intact."""
    raw_batch = {
        "obs": [
            torch.arange(6, dtype=torch.float32).reshape(2, 3),
            (torch.tensor([10, 20], dtype=torch.int32), "camera_left"),
        ],
        "meta": {
            "episode_id": 42,
            "scale": 0.25,
            "optional": None,
        },
    }
    prefetcher = CUDAStreamPrefetcher([raw_batch], torch.device("cpu"))

    yielded = list(prefetcher)

    assert len(yielded) == 1
    out = yielded[0]
    assert isinstance(out, dict)
    assert isinstance(out["obs"], list)
    assert isinstance(out["obs"][1], tuple)
    assert torch.equal(out["obs"][0], raw_batch["obs"][0])
    assert torch.equal(out["obs"][1][0], raw_batch["obs"][1][0])
    assert out["obs"][1][1] == "camera_left"
    assert out["meta"] == {"episode_id": 42, "scale": 0.25, "optional": None}


def test_empty_loader_raises_stop_iteration() -> None:
    """An empty loader immediately raises ``StopIteration``."""
    prefetcher = CUDAStreamPrefetcher([], torch.device("cpu"))

    it = iter(prefetcher)
    assert it is prefetcher
    with pytest.raises(StopIteration):
        next(it)


def test_next_without_iter_auto_initializes() -> None:
    """Calling ``next(prefetcher)`` directly without ``iter(prefetcher)`` auto-initializes."""
    b0 = torch.tensor([1.0, 2.0])
    b1 = torch.tensor([3.0, 4.0])
    prefetcher = CUDAStreamPrefetcher([b0, b1], torch.device("cpu"))

    first = next(prefetcher)
    second = next(prefetcher)

    assert torch.equal(first, b0)
    assert torch.equal(second, b1)
    with pytest.raises(StopIteration):
        next(prefetcher)


def test_reiteration_across_multiple_epochs() -> None:
    """The same ``CUDAStreamPrefetcher`` instance can be re-iterated across multiple epochs."""
    batches = [
        {"x": torch.tensor([i, i + 1], dtype=torch.float32), "step": i}
        for i in range(3)
    ]
    prefetcher = CUDAStreamPrefetcher(batches, torch.device("cpu"))

    epoch1 = list(prefetcher)
    epoch2 = list(prefetcher)

    assert len(epoch1) == 3
    assert len(epoch2) == 3
    for idx in range(3):
        assert epoch1[idx]["step"] == idx
        assert epoch2[idx]["step"] == idx
        assert torch.equal(epoch1[idx]["x"], batches[idx]["x"])
        assert torch.equal(epoch2[idx]["x"], batches[idx]["x"])


def test_cpu_device_does_not_create_cuda_stream() -> None:
    """Non-CUDA devices transfer synchronously without creating a CUDA stream."""
    with patch("torch.cuda.Stream") as mock_stream_cls:
        prefetcher = CUDAStreamPrefetcher([torch.tensor([1.0])], torch.device("cpu"))
        out = list(prefetcher)

    assert len(out) == 1
    mock_stream_cls.assert_not_called()


def test_mocked_cuda_path_uses_stream_wait_record_and_non_blocking() -> None:
    """CUDA path creates a stream, moves with ``non_blocking=True``, waits, and records stream."""
    move_calls: list[dict[str, Any]] = []
    batches = [
        {
            "img": _SpyHostTensor(torch.tensor([1.0, 2.0]), move_calls),
            "nested": (
                _SpyHostTensor(torch.tensor([3.0]), move_calls),
                "tag_0",
            ),
        },
        {
            "img": _SpyHostTensor(torch.tensor([4.0, 5.0]), move_calls),
            "nested": (
                _SpyHostTensor(torch.tensor([6.0]), move_calls),
                "tag_1",
            ),
        },
    ]

    mock_prefetch_stream = MagicMock(name="prefetch_stream")
    mock_current_stream = MagicMock(name="current_stream")
    cuda_device = torch.device("cuda", 0)

    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.Stream", return_value=mock_prefetch_stream) as mock_stream_cls,
        patch("torch.cuda.stream", return_value=nullcontext()) as mock_stream_ctx,
        patch("torch.cuda.current_stream", return_value=mock_current_stream),
    ):
        prefetcher = CUDAStreamPrefetcher(batches, cuda_device)
        yielded = list(prefetcher)

    mock_stream_cls.assert_called_once_with(device=cuda_device)
    assert mock_stream_ctx.call_count >= len(batches)
    assert mock_current_stream.wait_stream.call_count == len(batches)
    for call in mock_current_stream.wait_stream.call_args_list:
        assert call.args == (mock_prefetch_stream,)

    assert len(move_calls) == 4
    for call in move_calls:
        assert call["kwargs"].get("non_blocking") is True

    assert len(yielded) == 2
    for idx, batch in enumerate(yielded):
        img = batch["img"]
        nested_tensor, tag = batch["nested"]
        assert isinstance(img, _FakeCudaTensor)
        assert isinstance(nested_tensor, _FakeCudaTensor)
        assert img.recorded_streams == [mock_current_stream]
        assert nested_tensor.recorded_streams == [mock_current_stream]
        assert tag == f"tag_{idx}"


def test_record_stream_skips_cpu_tensors_and_nontensors() -> None:
    """``_record_stream`` safely skips CPU tensors and non-tensor values in nested containers."""
    prefetcher = CUDAStreamPrefetcher([], torch.device("cpu"))
    fake_stream = MagicMock(name="stream")
    fake_cuda = _FakeCudaTensor(torch.tensor([1.0]))
    payload = {
        "cpu_tensor": torch.tensor([1.0, 2.0]),
        "cuda_tensor": fake_cuda,
        "list": [None, "text", 123, 4.5, (torch.tensor([3]),)],
    }

    prefetcher._record_stream(payload, fake_stream)

    assert fake_cuda.recorded_streams == [fake_stream]
