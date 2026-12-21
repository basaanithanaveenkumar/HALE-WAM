"""Standard-library logging handler that routes records into loguru."""

from __future__ import annotations

import logging

from loguru import logger


class InterceptHandler(logging.Handler):
    """Forward stdlib ``logging`` records from third-party libraries into ``loguru``."""

    def emit(self, record: logging.LogRecord) -> None:
        """Emit a single stdlib ``LogRecord`` through ``loguru.logger``."""
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())
