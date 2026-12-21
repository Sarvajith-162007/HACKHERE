"""Centralized logging configuration for the HACKHERE data pipeline."""

from __future__ import annotations

import logging
from pathlib import Path


DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
    logger_name: str | None = None,
) -> logging.Logger:
    """Configure console and optional file logging safely without duplicating handlers.

    Args:
        level: Standard logging level (e.g. ``logging.INFO``).
        log_file: Optional path to a log file. Parent directories are created.
        logger_name: Optional logger name; defaults to ``"hackhere"``.

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    logger = logging.getLogger(logger_name or "hackhere")
    logger.setLevel(level)

    formatter = logging.Formatter(fmt=DEFAULT_LOG_FORMAT, datefmt=DEFAULT_DATE_FORMAT)

    has_console = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = str(log_path.resolve())
        has_file = any(
            isinstance(h, logging.FileHandler) and str(Path(h.baseFilename).resolve()) == resolved
            for h in logger.handlers
        )
        if not has_file:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the ``hackhere`` hierarchy."""
    if name.startswith("hackhere"):
        return logging.getLogger(name)
    return logging.getLogger(f"hackhere.{name}")
