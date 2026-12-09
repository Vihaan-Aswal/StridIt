"""Sanitized diagnostics report builder for Copy Diagnostics (M6A-04, FR-Y12, T-U08).

Deliberately does NOT import ``torch`` or ``vmt.workers`` so it is safe to call
directly from the PySide6 UI process.
"""

from __future__ import annotations

import importlib.metadata
import platform
import re
import shutil
import sys
from pathlib import Path

from vmt.core.config import AppConfig
from vmt.core.hardware import HardwareReport
from vmt.core.identity import APP_NAME, APP_VERSION
from vmt.core.paths import get_data_root, get_log_file_path
from vmt.pipeline.ffmpeg_utils import run_tool

_USER_DIR_RE = re.compile(r"(?i)[A-Z]:[\\/]Users[\\/][^\\/\s\"']+")
_MEDIA_PATH_RE = re.compile(
    r"(?i)(?:[A-Z]:[\\/]|\\\\)[^\r\n\"'<>|]*?\.(?:mp4|mov|mkv|avi|mxf|webm|m4v|vmt\.json)"
)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _ffmpeg_version_line() -> str:
    try:
        res = run_tool("ffmpeg", ["-version"], timeout_s=5.0)
        if res.returncode == 0 and res.stdout:
            return res.stdout.decode("utf-8", errors="replace").splitlines()[0].strip()
    except Exception:
        pass
    return "not found"


def sanitize_log_text(text: str, *, include_media_paths: bool = False) -> str:
    """Redact user profile names and (by default) media file paths from log text."""
    out = text
    if not include_media_paths:
        out = _MEDIA_PATH_RE.sub("<MEDIA_PATH>", out)
    return _USER_DIR_RE.sub("<USER_DIR>", out)


def _read_log_tail(log_path: Path, max_lines: int) -> str:
    if not log_path.is_file():
        return "(log file not created yet)"
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"(unable to read log: {exc})"
    return "\n".join(lines[-max_lines:]) if lines else "(log is empty)"


def _free_gb(path: Path) -> str:
    probe = path if path.exists() else path.parent
    try:
        usage = shutil.disk_usage(probe)
        return f"{usage.free / (1024**3):.2f} GB free"
    except OSError:
        return "unknown free space"


def collect_diagnostics_text(
    *,
    config: AppConfig,
    hardware: HardwareReport,
    include_media_paths: bool = False,
    max_log_lines: int = 200,
) -> str:
    """Build a sanitized diagnostics report suitable for clipboard copy (T-U08)."""
    data_root = get_data_root()
    models_dir = config.resolved_models_dir()
    mode = "frozen" if bool(getattr(sys, "frozen", False)) else "dev"

    gpu = hardware.selected_gpu
    if gpu is not None:
        gpu_line = (
            f"{gpu.name} ({gpu.vram_total_mb} MB total, {gpu.vram_free_mb} MB free, "
            f"driver={hardware.driver_version or 'unknown'}, ai_ready={hardware.ai_ready})"
        )
    else:
        gpu_line = f"none (nvml_error={hardware.nvml_error or 'none'})"

    raw_log = _read_log_tail(get_log_file_path(), max_log_lines)
    clean_log = sanitize_log_text(raw_log, include_media_paths=include_media_paths)

    data_root_str = sanitize_log_text(str(data_root), include_media_paths=True)
    models_dir_str = sanitize_log_text(str(models_dir), include_media_paths=True)

    lines = [
        f"=== {APP_NAME} Diagnostics ===",
        f"App: {APP_NAME} v{APP_VERSION} ({mode})",
        f"OS: {platform.platform()}",
        f"Python: {platform.python_version()}",
        f"PySide6: {_pkg_version('PySide6')}",
        f"PyAV: {_pkg_version('av')}",
        f"PyTorch: {_pkg_version('torch')}",
        f"FFmpeg: {_ffmpeg_version_line()}",
        f"GPU: {gpu_line}",
        f"Power: {hardware.power_source}",
        f"Data root: {data_root_str} ({_free_gb(data_root)})",
        f"Models dir: {models_dir_str} ({_free_gb(models_dir)})",
        (
            "Settings: "
            f"matting_budget_mp={config.matting_budget_mp}, "
            f"refine_edges={config.refine_edges}, "
            f"vram_cap_gb={config.vram_cap_gb}, "
            f"autosave_interval_s={config.autosave_interval_s}, "
            f"keep_session_for_resume={config.keep_session_for_resume}"
        ),
        "",
        f"--- Recent Log (last {max_log_lines} lines) ---",
        clean_log,
    ]
    return "\n".join(lines).rstrip() + "\n"
