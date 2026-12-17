"""Unit tests for M0-03 rotating logging and T-D06 (20 MB -> <= 3 files of 5 MB)."""

from __future__ import annotations

import logging
from pathlib import Path

from stridit.core.config import AppConfig
from stridit.core.identity import LOG_FILENAME
from stridit.core.logging_setup import configure_logging, shutdown_logging


def test_td06_20mb_logs_capped_at_3_files_of_5mb(stridit_data_dir: Path) -> None:
    """T-D06: Generate 20 MB of log lines -> at most 3 files, each <= 5 MB."""
    cfg = AppConfig(log_max_mb=5, log_files=3)
    log = configure_logging(cfg, level=logging.INFO, logger_name="stridit.test_td06")
    try:
        # Each message is ~1 KB; 21,000 messages > 20 MB total output.
        payload = "X" * 1000
        for i in range(21_000):
            log.info("seq=%06d %s", i, payload)
    finally:
        shutdown_logging(logger_name="stridit.test_td06")

    logs_dir = stridit_data_dir / "logs"
    files = sorted(logs_dir.glob(f"{LOG_FILENAME}*"))
    assert 1 <= len(files) <= 3, f"Expected <= 3 log files, got {len(files)}: {files}"

    max_bytes = 5 * 1024 * 1024
    for f in files:
        size = f.stat().st_size
        assert size <= max_bytes, f"{f.name} exceeded 5 MB: {size} bytes"
