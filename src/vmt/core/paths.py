"""Runtime data-root path resolution honoring DATA_DIR_ENV_VAR (CR-03, docs/04 §3, P-17)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from vmt.core.identity import (
    CONFIG_FILENAME,
    DATA_DIR_ENV_VAR,
    DATA_DIR_NAME,
    LOG_FILENAME,
    PORTABLE_CONFIG_FILENAME,
)


def resolve_portable_data_root(exe_dir: Path | None = None) -> Path | None:
    """Return the data root from ``portable.json`` beside the frozen executable, if present."""
    if exe_dir is not None:
        base_dir = exe_dir.resolve()
    elif bool(getattr(sys, "frozen", False)):
        base_dir = Path(sys.executable).resolve().parent
    else:
        return None

    marker = base_dir / PORTABLE_CONFIG_FILENAME
    if not marker.is_file():
        return None
    try:
        raw = json.loads(marker.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    val = raw.get("data_root")
    if not isinstance(val, str) or not val.strip():
        return None
    target = Path(val.strip()).expanduser()
    if not target.is_absolute():
        target = base_dir / target
    return target.resolve()


def get_data_root() -> Path:
    """Return the runtime data root directory.

    Priority:
      1. ``DATA_DIR_ENV_VAR`` when set and non-empty.
      2. ``portable.json`` beside the frozen executable (standalone portable mode).
      3. ``%LOCALAPPDATA%\\<DATA_DIR_NAME>``.
    """
    override = os.environ.get(DATA_DIR_ENV_VAR, "").strip()
    if override:
        return Path(override).expanduser().resolve()
    portable = resolve_portable_data_root()
    if portable is not None:
        return portable
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (Path(local_app_data) / DATA_DIR_NAME).resolve()
    return (Path.home() / "AppData" / "Local" / DATA_DIR_NAME).resolve()


def get_config_path() -> Path:
    """Return the path to ``config.json`` under the runtime data root."""
    return get_data_root() / CONFIG_FILENAME


def get_batch_queue_path() -> Path:
    """Return the path to ``batch_queue.json`` under the runtime data root."""
    return get_data_root() / "batch_queue.json"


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
