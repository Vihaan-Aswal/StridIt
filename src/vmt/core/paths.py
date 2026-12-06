"""Runtime data-root path resolution honoring DATA_DIR_ENV_VAR (CR-03, docs/04 §3, P-17)."""

from __future__ import annotations

import os
from pathlib import Path

from vmt.core.identity import (
    CONFIG_FILENAME,
    DATA_DIR_ENV_VAR,
    DATA_DIR_NAME,
    LOG_FILENAME,
)


def get_data_root() -> Path:
    """Return the runtime data root directory.

    Honors ``DATA_DIR_ENV_VAR`` when set; otherwise defaults to
    ``%LOCALAPPDATA%\\<DATA_DIR_NAME>``.
    """
    override = os.environ.get(DATA_DIR_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (Path(local_app_data) / DATA_DIR_NAME).resolve()
    return (Path.home() / "AppData" / "Local" / DATA_DIR_NAME).resolve()


def get_config_path() -> Path:
    """Return the path to ``config.json`` under the runtime data root."""
    return get_data_root() / CONFIG_FILENAME


def get_logs_dir() -> Path:
    """Return the ``logs`` directory under the runtime data root."""
    return get_data_root() / "logs"


def get_log_file_path() -> Path:
    """Return the primary rotating log file path."""
    return get_logs_dir() / LOG_FILENAME


def get_sessions_dir() -> Path:
    """Return the ``sessions`` directory under the runtime data root."""
    return get_data_root() / "sessions"


def get_models_dir(configured_models_dir: str | None = None) -> Path:
    """Return the models directory, defaulting to ``<data_root>\\models``."""
    if configured_models_dir:
        return Path(configured_models_dir).expanduser().resolve()
    return get_data_root() / "models"
