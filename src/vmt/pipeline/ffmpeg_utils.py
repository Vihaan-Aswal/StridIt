"""Shared FFmpeg/FFprobe subprocess and Windows long-path helpers (FR-M05, D-09)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from vmt.core.errors import FfmpegError


def normalize_media_path(path: str | Path) -> Path:
    """Resolve ``path`` without mutating the source file."""
    return Path(path).resolve()


def ffmpeg_path_arg(path: str | Path) -> str:
    """Return a path string safe for FFmpeg/FFprobe on Windows, including >260 chars."""
    raw = str(path)
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    abs_path = os.path.abspath(raw)
    if len(abs_path) >= 248:
        if abs_path.startswith("\\\\"):
            return "\\\\?\\UNC\\" + abs_path[2:]
        return "\\\\?\\" + abs_path
    return abs_path


def find_executable(name: str) -> str:
    """Locate ``ffmpeg`` or ``ffprobe`` on PATH or raise ``FfmpegError``."""
    found = shutil.which(name)
    if found is None:
        raise FfmpegError(f"Required executable '{name}' was not found on PATH.")
    return found


def run_tool(
    executable: str,
    args: list[str],
    *,
    timeout_s: float | None = 60.0,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``executable`` with an explicit argument list (never a shell string)."""
    exe = find_executable(executable)
    cmd = [exe, *args]
    try:
        return subprocess.run(
            cmd,
            capture_output=True,
            check=False,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise FfmpegError(f"{executable} timed out after {timeout_s}s.") from exc
    except OSError as exc:
        raise FfmpegError(f"Failed to start {executable}: {exc}") from exc


def tail_stderr(stderr: bytes, max_lines: int = 20) -> str:
    """Decode the last ``max_lines`` of stderr safely."""
    text = stderr.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])
