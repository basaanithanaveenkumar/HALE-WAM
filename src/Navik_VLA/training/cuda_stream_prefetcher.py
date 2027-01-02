"""Asynchronous CUDA stream batch prefetcher overlapping H2D copies with compute."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch


class CUDAStreamPrefetcher:
    """Overlaps host-to-device transfers with GPU compute using a dedicated CUDA stream.

    On non-CUDA devices (CPU / MPS), transfers tensors synchronously without creating a stream.
    """

    def __init__(self, loader: Iterable[Any], device: torch.device) -> None:
        """Store iterable ``loader`` and target ``device``."""
        self._loader = loader
        self._device = torch.device(device)
        self._use_cuda_stream = self._device.type == "cuda" and torch.cuda.is_available()
        self._stream: torch.cuda.Stream | None = None
        self._iterator: Iterator[Any] | None = None
        self._next_batch: Any = None
        self._exhausted = False

    def _move(self, obj: Any, *, non_blocking: bool) -> Any:
        """Recursively move tensors inside nested dicts, lists, or tuples to ``self._device``."""
        if torch.is_tensor(obj):
            return obj.to(self._device, non_blocking=non_blocking)
        if isinstance(obj, dict):
            return {k: self._move(v, non_blocking=non_blocking) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self._move(v, non_blocking=non_blocking) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self._move(v, non_blocking=non_blocking) for v in obj)
        return obj

    def _record_stream(self, obj: Any, stream: torch.cuda.Stream) -> None:
        """Mark moved tensors as used by ``stream`` so caching allocator never frees early."""
        if torch.is_tensor(obj):
            if obj.is_cuda:
                obj.record_stream(stream)
        elif isinstance(obj, dict):
            for v in obj.values():
                self._record_stream(v, stream)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                self._record_stream(v, stream)

    def _preload(self) -> None:
        """Pull the next raw batch and enqueue its async H2D copy onto ``self._stream``."""
        assert self._iterator is not None
        try:
            raw_batch = next(self._iterator)
        except StopIteration:
            self._next_batch = None
            self._exhausted = True
            return
        if self._stream is not None:
            with torch.cuda.stream(self._stream):
                self._next_batch = self._move(raw_batch, non_blocking=True)
        else:
            self._next_batch = self._move(raw_batch, non_blocking=False)

    def __iter__(self) -> CUDAStreamPrefetcher:
        """Reset iteration and prime the prefetch slot with the first batch."""
        self._iterator = iter(self._loader)
        self._exhausted = False
        self._next_batch = None
        if self._use_cuda_stream:
            self._stream = torch.cuda.Stream(device=self._device)
        else:
            self._stream = None
        self._preload()
        return self

    def __next__(self) -> Any:
        """Wait for the prefetched batch, kick off the next transfer, and yield current batch."""
        if self._iterator is None:
            self.__iter__()
        if self._exhausted and self._next_batch is None:
            raise StopIteration
        current = self._next_batch
        if self._stream is not None:
            cur_stream = torch.cuda.current_stream(self._device)
            cur_stream.wait_stream(self._stream)  # ensure H2D finished before compute
            self._record_stream(current, cur_stream)  # guard allocator reuse
        self._preload()
        return current
