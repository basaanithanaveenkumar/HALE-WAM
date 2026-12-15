"""HALE-WAM (Halo-VLA): a vision-language-action world model."""

from __future__ import annotations

import os
import sys
import warnings

from loguru import logger

__version__ = "0.1.0"

_DEFAULT_STDERR_REMOVED = False
_DEFAULT_SINK_ID: int | None = None


def configure_runtime_logging() -> None:
    """Configure concise ``INFO`` logging by default and filter upstream LFM3 cache warnings.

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

    # LiquidAI/LFM3 cached modeling_lfm3.py (Transformers v4 style) emits repeated
    # past_key_values / cache_params deprecation FutureWarnings under Transformers v5.
    warnings.filterwarnings("ignore", message=r".*past_key_values.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*cache_params.*", category=FutureWarning)


configure_runtime_logging()
