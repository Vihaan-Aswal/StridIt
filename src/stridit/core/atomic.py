"""Atomic file write helpers (docs/04 §5, NFR-F3).

All persistent writes go to ``<name>.partial`` in the same directory,
flush + ``os.fsync``, and atomically replace the destination via ``os.replace``
with retry on transient Windows ``PermissionError``.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

PARTIAL_SUFFIX = ".partial"
REPLACE_MAX_RETRIES = 5
REPLACE_BACKOFF_SEC = 0.01


def replace_with_retry(src: Path, dst: Path) -> None:
    """Replace dst with src, retrying up to 5 times with exponential backoff on Windows."""
    delay = REPLACE_BACKOFF_SEC
    for attempt in range(REPLACE_MAX_RETRIES):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == REPLACE_MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2.0


def unlink_with_retry(path: Path) -> None:
    """Unlink ``path``, ignoring missing files and retrying Windows PermissionError."""
    delay = REPLACE_BACKOFF_SEC
    for attempt in range(REPLACE_MAX_RETRIES):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt == REPLACE_MAX_RETRIES - 1:
                raise
            time.sleep(delay)
            delay *= 2.0


_replace_with_retry = replace_with_retry


def atomic_write_bytes(dest: Path, data: bytes, *, fsync: bool = True) -> None:
    """Write raw bytes to ``dest`` atomically via a same-directory ``.partial`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}{PARTIAL_SUFFIX}")
    created_partial = False
    try:
        with partial.open("wb") as fh:
            created_partial = True
            fh.write(data)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        _replace_with_retry(partial, dest)
    except BaseException:
        if created_partial and partial.exists():
            with contextlib.suppress(OSError):
                partial.unlink()
        raise


def atomic_write_text(
    dest: Path, text: str, *, encoding: str = "utf-8", fsync: bool = True
) -> None:
    """Write UTF-8 text to ``dest`` atomically."""
    atomic_write_bytes(dest, text.encode(encoding), fsync=fsync)


def atomic_write_json(
    dest: Path, payload: Any, *, fsync: bool = True, compact: bool = False
) -> None:
    """Serialize ``payload`` as JSON and write atomically."""
    if compact:
        text = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    else:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    atomic_write_text(dest, text, encoding="utf-8", fsync=fsync)
