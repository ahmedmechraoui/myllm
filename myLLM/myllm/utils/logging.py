"""Structured logging setup.

We use the stdlib ``logging`` module with a simple JSON-ish formatter
so logs are greppable. A default logger named ``"myllm"`` is configured
on first call to :func:`get_logger`.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional


_CONFIGURED = False
_DEFAULT_LOGGER_NAME = "myllm"


class _SimpleFormatter(logging.Formatter):
    """A minimal formatter: ``[time] LEVEL name: message``."""

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.created))
        return f"[{ts}] {record.levelname:<5} {record.name}: {record.getMessage()}"


def setup_logging(
    level: int = logging.INFO,
    log_file: Optional[str | Path] = None,
    logger_name: str = _DEFAULT_LOGGER_NAME,
) -> logging.Logger:
    """Configure (and return) a logger with stdout + optional file handler.

    Safe to call multiple times — only the first call installs handlers.
    """
    global _CONFIGURED
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    if _CONFIGURED:
        return logger
    fmt = _SimpleFormatter()
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    _CONFIGURED = True
    return logger


def get_logger(name: str = _DEFAULT_LOGGER_NAME) -> logging.Logger:
    """Return the configured ``myllm`` logger (configuring if needed)."""
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(name)
