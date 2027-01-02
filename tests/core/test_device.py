"""Unit tests for Navik_VLA.core.device from the Wave 1 public API specification."""

import random

import numpy as np
import pytest
import torch

from Navik_VLA.core.device import (
    DeviceError,
    device_summary,
    get_device,
    manual_seed_all,
    resolve_device,
)


def test_resolve_device_cpu_and_default() -> None:
    """Spec 3: resolve_device returns torch.device('cpu') for CPU and valid default for None."""
    cpu_device = resolve_device("cpu")
    cpu_strict = resolve_device("cpu", strict=True)
    default_device = resolve_device()

    assert isinstance(cpu_device, torch.device)
    assert cpu_device == torch.device("cpu")
    assert cpu_strict == torch.device("cpu")
    assert isinstance(default_device, torch.device)
    assert default_device.type in {"cpu", "cuda", "mps"}


def test_get_device_matches_resolve_device() -> None:
    """Spec 3: get_device returns 'cpu' for CPU requests and matches resolve_device default."""
    assert get_device("cpu") == "cpu"
    assert get_device("cpu", strict=True) == "cpu"

    default_name = get_device()
    assert isinstance(default_name, str)
    assert torch.device(default_name).type == resolve_device().type


def test_unknown_device_raises_device_error() -> None:
    """Spec 3: unknown device names raise DeviceError across resolve_device and get_device."""
    assert issubclass(DeviceError, Exception)

    for strict_mode in (False, True):
        with pytest.raises(DeviceError):
            resolve_device("unknown_quantum_accelerator", strict=strict_mode)
        with pytest.raises(DeviceError):
            get_device("unknown_quantum_accelerator", strict=strict_mode)


def test_unavailable_backend_strict_vs_fallback() -> None:
    """Spec 3: unavailable hardware falls back when strict=False and raises when strict=True."""
    unavailable_backends: list[str] = []
    if not torch.backends.mps.is_available():
        unavailable_backends.append("mps")
    if not torch.cuda.is_available():
        unavailable_backends.append("cuda")

    if not unavailable_backends:
        pytest.skip("Both CUDA and MPS are simultaneously available on this host.")

    for backend in unavailable_backends:
        fallback_dev = resolve_device(backend, strict=False)
        assert isinstance(fallback_dev, torch.device)
        assert fallback_dev.type != backend

        fallback_name = get_device(backend, strict=False)
        assert isinstance(fallback_name, str)
        assert not fallback_name.startswith(backend)

        with pytest.raises(DeviceError):
            resolve_device(backend, strict=True)
        with pytest.raises(DeviceError):
            get_device(backend, strict=True)


def test_manual_seed_all_reproducibility_across_rngs() -> None:
    """Spec 3 / Section 8: manual_seed_all seeds Python and PyTorch deterministically."""
    assert manual_seed_all(4242) is None
    first_py = random.random()
    first_torch = torch.randn(5)

    manual_seed_all(4242)
    second_py = random.random()
    second_torch = torch.randn(5)

    assert first_py == second_py
    assert torch.equal(first_torch, second_torch)

    manual_seed_all(9999)
    assert random.random() != first_py
    assert not torch.equal(torch.randn(5), first_torch)


def test_device_summary_keys_and_values() -> None:
    """Spec 3: device_summary exposes torch, backends, best, cuda_version, hip_version, mps."""
    summary = device_summary()
    expected_keys = {"torch", "backends", "best", "cuda_version", "hip_version", "mps"}

    assert isinstance(summary, dict)
    assert expected_keys.issubset(summary.keys())
    assert isinstance(summary["torch"], str)
    assert torch.__version__ in summary["torch"]
    assert "cpu" in summary["backends"]
    assert isinstance(summary["best"], str)
    assert torch.device(summary["best"]).type == resolve_device().type
    assert summary["cuda_version"] == torch.version.cuda
    assert isinstance(summary["hip_version"], str | None)
    assert isinstance(summary["mps"], bool | dict)
