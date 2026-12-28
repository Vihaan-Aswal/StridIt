"""Runtime 3-tier storage path resolution (CR-03, P-17, v1.0.0).

Resolution priority (never requires admin elevation beside Program Files):
  1. Environment override (dev/CI/tests): ``DATA_DIR_ENV_VAR`` (or legacy fallback).
  2. Portable mode: ``portable.json`` beside the frozen executable.
  3. Installed mode (Windows): per-user ``HKCU\\<REGISTRY_KEY_PATH>`` via stdlib
     ``winreg``, falling back cleanly to ``%LOCALAPPDATA%\\<DATA_DIR_NAME>``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stridit.core.identity import (
    CONFIG_FILENAME,
    DATA_DIR_ENV_VAR,
    DATA_DIR_NAME,
    LEGACY_DATA_DIR_ENV_VAR,
    LOG_FILENAME,
    PORTABLE_CONFIG_FILENAME,
    REGISTRY_KEY_PATH,
)

logger = logging.getLogger(__name__)

StorageTier = Literal["env", "portable", "installed"]


@dataclass(frozen=True)
class StoragePreferences:
    """Resolved runtime storage directories and active tier."""

    data_dir: Path
    models_dir: Path
    default_export_dir: Path
    tier: StorageTier


RegistryReader = Callable[[str], dict[str, str]]
RegistryWriter = Callable[[str, dict[str, str | None]], bool]


def _default_winreg_reader(subkey: str) -> dict[str, str]:
    if os.name != "nt":
        return {}
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
            out: dict[str, str] = {}
            for name in ("DataDir", "ModelsDir", "DefaultExportDir"):
                try:
                    val, _ = winreg.QueryValueEx(key, name)
                    if isinstance(val, str) and val.strip():
                        out[name] = val.strip()
                except FileNotFoundError:
                    continue
            return out
    except OSError:
        return {}


def _default_winreg_writer(subkey: str, values: dict[str, str | None]) -> bool:
    if os.name != "nt":
        return False
    try:
        import winreg

        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, subkey, 0, winreg.KEY_SET_VALUE) as key:
            for name, val in values.items():
                if val is not None and val.strip():
                    winreg.SetValueEx(key, name, 0, winreg.REG_SZ, val.strip())
                else:
                    with contextlib.suppress(FileNotFoundError):
                        winreg.DeleteValue(key, name)
        return True
    except OSError:
        return False


def is_env_storage_override() -> bool:
    """Return True when an environment data-dir override is active (dev/CI/tests)."""
    return bool(
        os.environ.get(DATA_DIR_ENV_VAR, "").strip()
        or os.environ.get(LEGACY_DATA_DIR_ENV_VAR, "").strip()
    )


def _env_data_root() -> Path | None:
    for var in (DATA_DIR_ENV_VAR, LEGACY_DATA_DIR_ENV_VAR):
        override = os.environ.get(var, "").strip()
        if override:
            return Path(override).expanduser().resolve()
    return None


def _resolve_relative(raw_val: str, base_dir: Path) -> Path:
    target = Path(raw_val.strip()).expanduser()
    if not target.is_absolute():
        target = base_dir / target
    return target.resolve()


def resolve_portable_config(exe_dir: Path | None = None) -> dict[str, Path] | None:
    """Return resolved paths from ``portable.json`` beside the frozen executable, if present."""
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
    data_val = raw.get("data_dir") or raw.get("data_root")
    if not isinstance(data_val, str) or not data_val.strip():
        return None
    out: dict[str, Path] = {"data_dir": _resolve_relative(data_val, base_dir)}
    for key in ("models_dir", "default_export_dir"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            out[key] = _resolve_relative(val, base_dir)
    return out


def resolve_portable_data_root(exe_dir: Path | None = None) -> Path | None:
    """Return the data root from ``portable.json`` beside the frozen executable, if present."""
    cfg = resolve_portable_config(exe_dir=exe_dir)
    return cfg["data_dir"] if cfg is not None else None


def read_registry_storage_prefs(
    *,
    reader: RegistryReader | None = None,
) -> dict[str, str]:
    """Read per-user storage overrides from ``HKCU\\<REGISTRY_KEY_PATH>``."""
    fn = reader if reader is not None else _default_winreg_reader
    return fn(REGISTRY_KEY_PATH)


def write_registry_storage_prefs(
    *,
    data_dir: str | None = None,
    default_export_dir: str | None = None,
    writer: RegistryWriter | None = None,
) -> bool:
    """Persist installed-mode storage overrides to ``HKCU\\<REGISTRY_KEY_PATH>``.

    Strictly a no-op (returns ``False``) when an env override or ``portable.json``
    is active and no explicit test ``writer`` is injected, preventing dev/test
    runs from ever mutating the host PC's live registry.
    """
    if writer is None and (is_env_storage_override() or resolve_portable_config() is not None):
        return False
    fn = writer if writer is not None else _default_winreg_writer
    return fn(
        REGISTRY_KEY_PATH,
        {
            "DataDir": data_dir,
            "DefaultExportDir": default_export_dir,
        },
    )


def _is_dir_writable(path: Path) -> bool:
    """Return True if ``path`` can be created and written to by the current user."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / f".write_probe_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _default_installed_data_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return (Path(local_app_data) / DATA_DIR_NAME).resolve()
    return (Path.home() / "AppData" / "Local" / DATA_DIR_NAME).resolve()


def resolve_storage_preferences(
    *,
    configured_models_dir: str | None = None,
    configured_export_dir: str | None = None,
    exe_dir: Path | None = None,
    registry_reader: RegistryReader | None = None,
) -> StoragePreferences:
    """Resolve storage folders and active tier deterministically.

    AI model weights always live inside ``<data_root>\\models`` regardless of
    any legacy ``configured_models_dir`` / ``portable.json`` / registry value.
    """
    del configured_models_dir
    env_root = _env_data_root()
    if env_root is not None:
        exports = (
            Path(configured_export_dir).expanduser().resolve()
            if configured_export_dir
            else (env_root / "exports")
        )
        return StoragePreferences(
            data_dir=env_root,
            models_dir=env_root / "models",
            default_export_dir=exports,
            tier="env",
        )

    portable = resolve_portable_config(exe_dir=exe_dir)
    if portable is not None:
        data_dir = portable["data_dir"]
        if _is_dir_writable(data_dir):
            exports = (
                Path(configured_export_dir).expanduser().resolve()
                if configured_export_dir
                else portable.get("default_export_dir", data_dir / "exports")
            )
            return StoragePreferences(
                data_dir=data_dir,
                models_dir=data_dir / "models",
                default_export_dir=exports,
                tier="portable",
            )
        logger.warning(
            "Portable data_dir %s is not writable; falling back to installed user storage",
            data_dir,
        )

    reg = read_registry_storage_prefs(reader=registry_reader)
    if "DataDir" in reg:
        candidate = Path(reg["DataDir"]).expanduser().resolve()
        if _is_dir_writable(candidate):
            data_dir = candidate
        else:
            logger.warning(
                "Installed DataDir %s is not writable; falling back to default user storage",
                candidate,
            )
            data_dir = _default_installed_data_root()
    else:
        data_dir = _default_installed_data_root()

    if configured_export_dir:
        exports = Path(configured_export_dir).expanduser().resolve()
    elif "DefaultExportDir" in reg:
        exports = Path(reg["DefaultExportDir"]).expanduser().resolve()
    else:
        exports = data_dir / "exports"

    return StoragePreferences(
        data_dir=data_dir,
        models_dir=data_dir / "models",
        default_export_dir=exports,
        tier="installed",
    )


def get_data_root() -> Path:
    """Return the runtime data root directory."""
    return resolve_storage_preferences().data_dir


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
    """Return the models directory (always ``<data_root>\\models``)."""
    del configured_models_dir
    return get_data_root() / "models"


def get_default_export_dir(configured_export_dir: str | None = None) -> Path:
    """Return the default export directory."""
    return resolve_storage_preferences(
        configured_export_dir=configured_export_dir
    ).default_export_dir


def build_reveal_command(path: Path) -> list[str] | None:
    """Return an ``explorer.exe`` command list that reliably opens or selects ``path``.

    Passes ``"/select,"`` as a separate argument so ``subprocess.list2cmdline``
    quotes only the path when it contains spaces, avoiding Explorer's fallback
    to ``Documents`` / ``This PC``.
    """
    target = path.expanduser().resolve()
    if target.is_dir():
        return ["explorer.exe", os.path.normpath(str(target))]
    if target.exists():
        return ["explorer.exe", "/select,", os.path.normpath(str(target))]
    if target.parent.is_dir():
        return ["explorer.exe", os.path.normpath(str(target.parent))]
    return None


def reveal_in_explorer(path: Path) -> list[str] | None:
    """Launch Windows Explorer to select ``path`` (or open its directory)."""
    cmd = build_reveal_command(path)
    if cmd is None:
        return None
    if os.name == "nt":
        subprocess.Popen(cmd)
    return cmd
