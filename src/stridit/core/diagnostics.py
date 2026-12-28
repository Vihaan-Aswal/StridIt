"""Sanitized diagnostics report builder for Copy Diagnostics (M6A-04, FR-Y12, T-U08).

Deliberately does NOT import ``torch`` or ``stridit.workers`` so it is safe to call
directly from the PySide6 UI process.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import re
import shutil
import sys
from pathlib import Path

from stridit.core.config import AppConfig
from stridit.core.hardware import HardwareReport
from stridit.core.identity import APP_NAME, APP_VERSION
from stridit.core.paths import get_data_root, get_log_file_path
from stridit.pipeline.ffmpeg_utils import run_tool

_USER_DIR_RE = re.compile(r"(?i)[A-Z]:[\\/](?:Users[\\/][^\\/\s\"'<>|]+|User-[^\\/\s\"'<>|]+)")
_TRACEBACK_FILE_RE = re.compile(r'File\s+"[^"]+"')
_MEDIA_PATH_RE = re.compile(
    r"(?i)(?:[A-Z]:[\\/]|\\\\)[^\r\n\"'<>|]*?\.(?:mp4|mov|mkv|avi|mxf|webm|m4v|vmt\.json)"
)
_WIN_DRIVE_PATH_RE = re.compile(r"(?i)[A-Z]:[\\/][^\r\n\"'<>|]+")
_TORCH_VER_RE = re.compile(r"""__version__\s*=\s*['"]([^'"]+)['"]""")


def _torch_version_without_import() -> str | None:
    """Read PyTorch version from ``torch/version.py`` without importing ``torch`` in UI."""
    search_roots: list[Path] = []
    meipass: object = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        search_roots.append(Path(meipass))
    for entry in sys.path:
        if entry:
            search_roots.append(Path(entry))
    for root in search_roots:
        ver_file = root / "torch" / "version.py"
        if ver_file.is_file():
            try:
                match = _TORCH_VER_RE.search(ver_file.read_text(encoding="utf-8", errors="replace"))
                if match:
                    return match.group(1)
            except OSError:
                pass
    return None


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        pass
    if name == "torch":
        found = _torch_version_without_import()
        if found:
            return found
        return "bundled (worker-only)" if bool(getattr(sys, "frozen", False)) else "not installed"
    if name in {"PySide6", "av"}:
        try:
            mod = importlib.import_module(name)
            ver = getattr(mod, "__version__", None)
            if isinstance(ver, str) and ver.strip():
                return ver.strip()
        except Exception:
            pass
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
    """Redact user profile names and (by default) all local/media/traceback paths from log text."""
    out = text
    if not include_media_paths:
        out = _TRACEBACK_FILE_RE.sub('File "<REDACTED_PATH>"', out)
        out = _MEDIA_PATH_RE.sub("<MEDIA_PATH>", out)
    out = _USER_DIR_RE.sub("<USER_DIR>", out)
    if not include_media_paths:
        out = _WIN_DRIVE_PATH_RE.sub("<PATH>", out)
    return out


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
