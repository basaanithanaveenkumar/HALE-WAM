"""Unit tests for EmbodimentSlots unified action-space slicing, packing, and masking."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from Navik_VLA.data.datasets.embodiment_slots import EmbodimentSlots

EXPECTED_SLICES: list[tuple[str, int, int]] = [
    ("bimanual_panda", 54, 70),
    ("aloha", 56, 70),
    ("simulation_bc", 56, 70),
    ("airbot_mmk2", 20, 56),
    ("egocentric", 0, 20),
]


class TestEmbodimentSlots:
    """Contract tests for slice_for, pack, and mask across all embodiments."""

    def test_unified_dim_and_slots_table(self) -> None:
        assert EmbodimentSlots.UNIFIED_DIM == 70
        assert EmbodimentSlots.SLOTS == {
            name: (start, stop) for name, start, stop in EXPECTED_SLICES
        }

    @pytest.mark.parametrize(("name", "start", "stop"), EXPECTED_SLICES)
    def test_slice_for_full_70d_space(self, name: str, start: int, stop: int) -> None:
        bounds = EmbodimentSlots.slice_for(name, 70)
        assert isinstance(bounds, tuple)
        assert bounds == (start, stop)

    @pytest.mark.parametrize(("name", "start", "stop"), EXPECTED_SLICES)
    def test_mask_matches_slot_full_70d(self, name: str, start: int, stop: int) -> None:
        m = EmbodimentSlots.mask(name, 70)
        assert isinstance(m, torch.Tensor)
        assert m.dtype == torch.float32
        assert m.shape == (70,)
        assert torch.all(m[start:stop] == 1.0)
        assert torch.all(m[:start] == 0.0)
        assert torch.all(m[stop:] == 0.0)

    @pytest.mark.parametrize(("name", "start", "stop"), EXPECTED_SLICES)
    def test_pack_places_actions_and_zeros_other_slots(
        self, name: str, start: int, stop: int
    ) -> None:
        width = stop - start
        raw = np.linspace(1.0, float(width), width, dtype=np.float32)
        packed = EmbodimentSlots.pack(raw, name, 70)

        assert isinstance(packed, np.ndarray)
        assert packed.shape == (70,)
        np.testing.assert_allclose(packed[start:stop], raw, atol=1e-6)
        assert np.all(packed[:start] == 0.0)
        assert np.all(packed[stop:] == 0.0)

    def test_pack_accepts_python_list(self) -> None:
        raw = [float(i) for i in range(1, 17)]
        packed = EmbodimentSlots.pack(raw, "bimanual_panda", 70)
        assert isinstance(packed, np.ndarray)
        assert packed.shape == (70,)
        np.testing.assert_allclose(packed[54:70], np.asarray(raw, dtype=np.float32), atol=1e-6)
        assert np.all(packed[:54] == 0.0)

    @pytest.mark.parametrize(("name", "start", "stop"), EXPECTED_SLICES)
    def test_fallback_when_total_dim_less_than_70(
        self, name: str, start: int, stop: int
    ) -> None:
        native_dim = stop - start
        total_dim = 50
        expected_end = min(native_dim, total_dim) if stop > total_dim else stop
        expected_start = 0 if stop > total_dim else start

        assert EmbodimentSlots.slice_for(name, total_dim) == (expected_start, expected_end)

        raw = np.ones(native_dim, dtype=np.float32)
        packed = EmbodimentSlots.pack(raw, name, total_dim)
        m = EmbodimentSlots.mask(name, total_dim)

        assert isinstance(packed, np.ndarray) and packed.shape == (total_dim,)
        assert isinstance(m, torch.Tensor) and m.dtype == torch.float32
        assert m.shape == (total_dim,)
        assert torch.all(m[expected_start:expected_end] == 1.0)
        assert torch.all(m[:expected_start] == 0.0)
        assert torch.all(m[expected_end:] == 0.0)
        np.testing.assert_allclose(
            packed[expected_start:expected_end],
            raw[: expected_end - expected_start],
            atol=1e-6,
        )

    @pytest.mark.parametrize(("name", "start", "stop"), EXPECTED_SLICES)
    def test_fallback_truncates_when_total_dim_smaller_than_native(
        self, name: str, start: int, stop: int
    ) -> None:
        native_dim = stop - start
        tiny_dim = 8
        assert EmbodimentSlots.slice_for(name, tiny_dim) == (0, tiny_dim)

        raw = np.arange(tiny_dim, dtype=np.float32)
        packed = EmbodimentSlots.pack(raw, name, tiny_dim)
        m = EmbodimentSlots.mask(name, tiny_dim)

        assert packed.shape == (tiny_dim,)
        np.testing.assert_allclose(packed, raw, atol=1e-6)
        assert torch.all(m == 1.0)
