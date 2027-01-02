"""HALE-WAM (Navik-VLA): a vision-language-action world model."""

from __future__ import annotations

import ctypes.util
import logging
import os
import sys
import warnings

from loguru import logger

__version__ = "0.1.0"

_DEFAULT_STDERR_REMOVED = False
_DEFAULT_SINK_ID: int | None = None

_TRANSFORMERS_KERNEL_FALLBACK_MESSAGES = (
    "`causal_conv1d_fn` is falling back to its reference PyTorch implementation",
    "`chunk_gated_delta_rule` is falling back to its reference PyTorch implementation",
)


class _OptionalKernelFallbackFilter(logging.Filter):
    """Drop missing-CUDA-kernel advisories on machines that cannot run those kernels.

    ``causal-conv1d`` is CUDA-only and ``flash-linear-attention`` needs Triton, so the
    reference PyTorch path is the only working path on Apple MPS / CPU. Keep the warning
    on CUDA machines where installing the packages would actually speed up Qwen3.5.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if not any(fragment in message for fragment in _TRANSFORMERS_KERNEL_FALLBACK_MESSAGES):
            return True
        try:
            import torch
        except Exception:
            return True
        return bool(torch.cuda.is_available())


def _install_optional_kernel_fallback_filter() -> None:
    """Attach :class:`_OptionalKernelFallbackFilter` to Transformers' hub-kernel logger once."""
    kernel_logger = logging.getLogger("transformers.integrations.hub_kernels")
    if not any(isinstance(f, _OptionalKernelFallbackFilter) for f in kernel_logger.filters):
        kernel_logger.addFilter(_OptionalKernelFallbackFilter())


def configure_runtime_logging() -> None:
    """Configure concise ``INFO`` logging by default and filter noisy cache FutureWarnings.

    Set ``HALE_LOG_LEVEL=DEBUG`` to inspect library registration and debug traces.
    """
    global _DEFAULT_STDERR_REMOVED, _DEFAULT_SINK_ID

    if not _DEFAULT_STDERR_REMOVED:
        try:
            logger.remove(0)
        except ValueError:
            pass
        _DEFAULT_STDERR_REMOVED = True

    if _DEFAULT_SINK_ID is not None:
        try:
            logger.remove(_DEFAULT_SINK_ID)
        except ValueError:
            pass

    level = os.environ.get("HALE_LOG_LEVEL", "INFO").strip().upper() or "INFO"
    _DEFAULT_SINK_ID = logger.add(sys.stderr, level=level, diagnose=False)

    # Some Transformers v4-style remote modeling files emit repeated
    # past_key_values / cache_params deprecation FutureWarnings under Transformers v5.
    warnings.filterwarnings("ignore", message=r".*past_key_values.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*cache_params.*", category=FutureWarning)
    _install_optional_kernel_fallback_filter()


def _configure_headless_mujoco_gl() -> None:
    """Select an offscreen MuJoCo GL backend on headless Linux before ``mujoco`` is imported."""
    if sys.platform != "linux" or "MUJOCO_GL" in os.environ:
        return
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    os.environ["MUJOCO_GL"] = "egl" if ctypes.util.find_library("EGL") else "osmesa"


_configure_headless_mujoco_gl()
configure_runtime_logging()
