"""Workspace and session lifecycle manager (M0-08, FR-S01, FR-S02, NFR-D2, docs/04 §3).

Implements exclusive Windows file locking on ``session.lock``, atomic
``manifest.json`` updates with ``partials`` tracking, clean teardown on close
(``T-D01``), and launch-time orphan + ``.partial`` export sweep (``T-D02``).
"""

from __future__ import annotations

import json
import logging
import msvcrt
import os
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from stridit.core.atomic import PARTIAL_SUFFIX, atomic_write_json
from stridit.core.identity import LOCK_FILENAME, MANIFEST_FILENAME
from stridit.core.paths import get_data_root, get_sessions_dir

logger = logging.getLogger(__name__)

APP_VERSION = "0.1.0"
DEFAULT_STALE_HOURS = 24.0


@dataclass
class SweepReport:
    """Summary of items removed during a launch-time orphan sweep."""

    removed_sessions: list[Path]
    removed_partials: list[Path]
    skipped_active_sessions: list[Path]


class SessionHandle:
    """Context-managed handle for an active video session."""

    def __init__(
        self,
        *,
        session_id: str,
        session_dir: Path,
        lock_file: IO[bytes],
        manifest: dict[str, Any],
        keep_session_for_resume: bool = False,
    ) -> None:
        self.session_id = session_id
        self.session_dir = session_dir
        self._lock_file: IO[bytes] | None = lock_file
        self._manifest = manifest
        self.keep_session_for_resume = keep_session_for_resume
        self._closed = False

    @property
    def manifest_path(self) -> Path:
        return self.session_dir / MANIFEST_FILENAME

    @property
    def lock_path(self) -> Path:
        return self.session_dir / LOCK_FILENAME

    @property
    def is_closed(self) -> bool:
        return self._closed

    def register_partial(self, partial_path: Path) -> None:
        """Record an in-progress export ``.partial`` path in ``manifest.json``."""
        resolved = str(partial_path.resolve())
        partials: list[str] = list(self._manifest.get("partials", []))
        if resolved not in partials:
            partials.append(resolved)
            self._manifest["partials"] = partials
            atomic_write_json(self.manifest_path, self._manifest)

    def clear_partial(self, partial_path: Path) -> None:
        """Remove a completed/cancelled ``.partial`` path from ``manifest.json``."""
        resolved = str(partial_path.resolve())
        partials: list[str] = list(self._manifest.get("partials", []))
        if resolved in partials:
            partials.remove(resolved)
            self._manifest["partials"] = partials
            atomic_write_json(self.manifest_path, self._manifest)

    def release_lock(self) -> None:
        """Release the exclusive Windows lock on ``session.lock``."""
        if self._lock_file is None:
            return
        fh = self._lock_file
        self._lock_file = None
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
        finally:
            fh.close()

    def close(self, *, keep_session_for_resume: bool | None = None) -> None:
        """Release lock and clean up the session directory per docs/04 §3."""
        if self._closed:
            return
        self._closed = True
        keep = (
            self.keep_session_for_resume
            if keep_session_for_resume is None
            else keep_session_for_resume
        )
        self.release_lock()
        if not self.session_dir.exists():
            return
        if keep:
            for pattern in ("track_seg_*", "matte_*"):
                for child in self.session_dir.glob(pattern):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
        else:
            for attempt in range(5):
                try:
                    shutil.rmtree(self.session_dir)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    if attempt == 4:
                        shutil.rmtree(self.session_dir, ignore_errors=True)
                    else:
                        time.sleep(0.05)

    def __enter__(self) -> SessionHandle:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def _try_acquire_lock(lock_path: Path) -> bool:
    """Return True if ``lock_path`` is unlocked (or missing), False if held."""
    if not lock_path.exists():
        return True
    try:
        with lock_path.open("r+b") as fh:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return True
    except OSError:
        return False


def _read_manifest_partials(session_dir: Path) -> list[Path]:
    """Read ``partials`` paths from a session's ``manifest.json`` safely."""
    manifest_path = session_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict):
        return []
    raw_partials = data.get("partials", [])
    if not isinstance(raw_partials, list):
        return []
    return [Path(p) for p in raw_partials if isinstance(p, str) and p.strip()]


class WorkspaceManager:
    """Manages runtime workspace sessions, exclusive locks, and orphan sweeps."""

    def __init__(self, data_root: Path | None = None) -> None:
        self._data_root = data_root.resolve() if data_root is not None else get_data_root()
        self._sessions_dir = (
            self._data_root / "sessions" if data_root is not None else get_sessions_dir()
        )

    @property
    def data_root(self) -> Path:
        return self._data_root

    @property
    def sessions_dir(self) -> Path:
        return self._sessions_dir

    def create_session(
        self,
        *,
        media_identity: dict[str, Any] | None = None,
        source_info: dict[str, Any] | None = None,
        settings: dict[str, Any] | None = None,
        keep_session_for_resume: bool = False,
        session_id: str | None = None,
    ) -> SessionHandle:
        """Create a new session folder, lock ``session.lock``, and write ``manifest.json``."""
        sid = session_id or uuid.uuid4().hex[:12]
        session_dir = self._sessions_dir / sid
        session_dir.mkdir(parents=True, exist_ok=True)

        lock_path = session_dir / LOCK_FILENAME
        lock_payload = json.dumps(
            {
                "pid": os.getpid(),
                "started": datetime.now(UTC).isoformat(),
                "app_version": APP_VERSION,
            },
            indent=2,
        ).encode("utf-8")

        fh = lock_path.open("w+b")
        try:
            fh.write(lock_payload)
            fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except BaseException:
            fh.close()
            raise

        manifest: dict[str, Any] = {
            "session_id": sid,
            "media_identity": media_identity or {},
            "source_info": source_info or {},
            "settings": settings or {},
            "chunks": [],
            "partials": [],
        }
        atomic_write_json(session_dir / MANIFEST_FILENAME, manifest)

        return SessionHandle(
            session_id=sid,
            session_dir=session_dir,
            lock_file=fh,
            manifest=manifest,
            keep_session_for_resume=keep_session_for_resume,
        )

    def sweep_orphans(self, *, max_age_hours: float = DEFAULT_STALE_HOURS) -> SweepReport:
        """Remove unlocked or stale orphan sessions and their recorded ``.partial`` files."""
        removed_sessions: list[Path] = []
        removed_partials: list[Path] = []
        skipped_active: list[Path] = []
        now = time.time()
        max_age_sec = max_age_hours * 3600.0

        if self._sessions_dir.is_dir():
            for entry in sorted(self._sessions_dir.iterdir()):
                if not entry.is_dir():
                    continue
                lock_path = entry / LOCK_FILENAME
                age_sec = now - entry.stat().st_mtime
                unlocked = _try_acquire_lock(lock_path)
                if not unlocked and age_sec <= max_age_sec:
                    skipped_active.append(entry)
                    continue

                # Delete every recorded .partial export file FIRST (docs/04 §3)
                for partial_path in _read_manifest_partials(entry):
                    if partial_path.exists():
                        try:
                            if partial_path.is_dir():
                                shutil.rmtree(partial_path)
                            else:
                                partial_path.unlink()
                            removed_partials.append(partial_path)
                        except OSError as exc:
                            logger.warning("Failed to remove partial %s: %s", partial_path, exc)

                shutil.rmtree(entry, ignore_errors=True)
                removed_sessions.append(entry)

        # Also delete *.partial files inside sessions/ and models/ older than max_age_hours
        for scan_root in (self._sessions_dir, self._data_root / "models"):
            if not scan_root.is_dir():
                continue
            stack = [scan_root]
            while stack:
                cur_dir = stack.pop()
                try:
                    with os.scandir(cur_dir) as it:
                        for de in it:
                            if de.is_dir(follow_symlinks=False):
                                stack.append(Path(de.path))
                            elif (
                                de.name.endswith(PARTIAL_SUFFIX)
                                and de.is_file(follow_symlinks=False)
                                and (now - de.stat(follow_symlinks=False).st_mtime) > max_age_sec
                            ):
                                p = Path(de.path)
                                try:
                                    p.unlink()
                                    removed_partials.append(p)
                                except OSError as exc:
                                    logger.warning("Failed to remove stale partial %s: %s", p, exc)
                except OSError:
                    continue

        return SweepReport(
            removed_sessions=removed_sessions,
            removed_partials=removed_partials,
            skipped_active_sessions=skipped_active,
        )
