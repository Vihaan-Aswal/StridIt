"""Rotating file logging setup (M0-03, FR-Y05, NFR-D3, T-D06).

Configures rotating UTF-8 file logs under ``<data_root>\\logs\\`` with
at most ``config.log_files`` files (default 3) of ``config.log_max_mb`` MB
each (default 5 MB). Never logs frame pixel data or personal paths by default.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from stridit.core.config import AppConfig
from stridit.core.identity import LOG_FILENAME
from stridit.core.paths import get_logs_dir

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    config: AppConfig | None = None,
    *,
    logs_dir: Path | None = None,
    level: int = logging.INFO,
    logger_name: str = "stridit",
) -> logging.Logger:
    """Configure a rotating file handler on ``logger_name`` and return the logger."""
    cfg = config if config is not None else AppConfig()
    target_dir = logs_dir if logs_dir is not None else get_logs_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / LOG_FILENAME

    max_bytes = cfg.log_max_mb * 1024 * 1024
    backup_count = max(0, cfg.log_files - 1)

    target_logger = logging.getLogger(logger_name)
    shutdown_logging(logger_name=logger_name)

    handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))

    target_logger.setLevel(level)
    target_logger.addHandler(handler)
    target_logger.propagate = False
    return target_logger


def shutdown_logging(*, logger_name: str = "stridit") -> None:
    """Flush, close, and detach all handlers on ``logger_name``."""
    target_logger = logging.getLogger(logger_name)
    for handler in list(target_logger.handlers):
        try:
            handler.flush()
            handler.close()
        finally:
            target_logger.removeHandler(handler)
