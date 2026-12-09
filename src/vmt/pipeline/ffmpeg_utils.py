"""Shared FFmpeg/FFprobe subprocess and Windows long-path helpers (FR-M05, D-09)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from vmt.core.errors import BadInputError, FfmpegError
from vmt.core.identity import FFMPEG_DIR_ENV_VAR

DEV_FFMPEG_BIN_DIR = Path(r"D:\Video Masking Project Downloads\tools\ffmpeg\bin")


def windows_creationflags() -> int:
    """Return ``CREATE_NO_WINDOW`` on Windows so GUI builds never flash a console."""
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def normalize_media_path(path: str | Path) -> Path:
    """Resolve ``path`` without mutating the source file."""
    return Path(path).resolve()


def ffmpeg_path_arg(path: str | Path) -> str:
    """Return a path string safe for FFmpeg/FFprobe on all platforms, including >260 chars."""
    raw = str(path)
    if "\x00" in raw:
        raise BadInputError("Media path contains invalid NUL byte.")
    if os.name == "nt" and raw.startswith("\\\\?\\"):
        return raw
    abs_path = os.path.abspath(raw)
    if os.name == "nt" and len(abs_path) >= 248:
        if abs_path.startswith("\\\\"):
            return "\\\\?\\UNC\\" + abs_path[2:]
        return "\\\\?\\" + abs_path
    return abs_path


def find_executable(name: str) -> str:
    """Locate ``ffmpeg`` or ``ffprobe`` in env, frozen bundle, PATH, or D:\\ dev dir."""
    exe_name = f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name

    env_dir = os.environ.get(FFMPEG_DIR_ENV_VAR, "").strip()
    if env_dir:
        env_candidate = Path(env_dir) / exe_name
        if env_candidate.is_file():
            return str(env_candidate)

    if bool(getattr(sys, "frozen", False)):
        exe_dir = Path(sys.executable).resolve().parent
        frozen_candidates = [exe_dir / "bin" / exe_name, exe_dir / exe_name]
        meipass: object = getattr(sys, "_MEIPASS", None)
        if isinstance(meipass, str) and meipass:
            frozen_candidates.insert(1, Path(meipass) / "bin" / exe_name)
        for cand in frozen_candidates:
            if cand.is_file():
                return str(cand)

    found = shutil.which(name)
    if found is not None:
        return found

    dev_candidate = DEV_FFMPEG_BIN_DIR / exe_name
    if dev_candidate.is_file():
        return str(dev_candidate)

    raise FfmpegError(f"Required executable '{name}' was not found on PATH or in bundled bin/.")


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
            creationflags=windows_creationflags(),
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
