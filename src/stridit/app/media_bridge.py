"""Non-blocking Qt bridge to the media worker with latest-frame-wins coalescing.

Satisfies M1-08, M1-10, FR-M02, NFR-P3, and NFR-P6 without importing
``stridit.workers`` or any ML/media-decode library in ``src/stridit/app/``.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from stridit.core.errors import VmtError, exception_to_vmt_error, format_error_for_user
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, open_shm_frame
from stridit.core.supervisor import WorkerSupervisor

logger = logging.getLogger(__name__)


class MediaBridge(QObject):
    """Asynchronous Qt signal bridge over ``WorkerSupervisor`` for ``media`` commands."""

    clip_opened = Signal(dict)
    clip_open_failed = Signal(str, str)
    clip_closed = Signal()
    frame_ready = Signal(int, QImage, float)
    worker_crashed = Signal(str)

    def __init__(
        self,
        supervisor: WorkerSupervisor,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._supervisor = supervisor
        self._lock = threading.Lock()
        self._generation = 0
        self._is_open = False
        self._inflight = False
        self._pending_index: int | None = None
        self._pending_t0 = 0.0
        self._frame_cache: collections.OrderedDict[tuple[int, int], QImage] = (
            collections.OrderedDict()
        )
        self._max_cache_entries = 24
        self._frame_count: int = 0

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._is_open

    def open_clip(
        self,
        path: Path,
        *,
        session_id: str,
        session_dir: Path,
        proxy_max_h: int = 720,
    ) -> None:
        """Open ``path`` on a background thread so the Qt main thread never blocks."""
        with self._lock:
            self._generation += 1
            self._is_open = False
            self._inflight = False
            self._pending_index = None
            self._frame_cache.clear()
            self._frame_count = 0
            gen = self._generation

        def _worker_open() -> None:
            try:
                if not self._supervisor.is_running("media"):
                    self._supervisor.start_worker("media", handshake_timeout=10.0)
                reply = self._supervisor.send_command(
                    "media",
                    "media.open",
                    {
                        "path": str(path),
                        "session_id": session_id,
                        "session_dir": str(session_dir),
                        "proxy_max_h": proxy_max_h,
                    },
                ).result(timeout=120.0)
            except VmtError as exc:
                with self._lock:
                    if gen != self._generation:
                        return
                self.clip_open_failed.emit("Cannot Open Video", format_error_for_user(exc))
                return
            except Exception as exc:
                with self._lock:
                    if gen != self._generation:
                        return
                vmt_err = exception_to_vmt_error(exc)
                self.clip_open_failed.emit("Cannot Open Video", format_error_for_user(vmt_err))
                return

            with self._lock:
                if gen != self._generation:
                    return
                self._is_open = True
                raw_fc = reply.payload.get("frame_count")
                if isinstance(raw_fc, int) and not isinstance(raw_fc, bool) and raw_fc > 0:
                    self._frame_count = raw_fc
            self.clip_opened.emit(dict(reply.payload))

        thread = threading.Thread(target=_worker_open, name="vmt-media-open", daemon=True)
        thread.start()

    def request_frame(self, index: int) -> None:
        """Request proxy frame ``index`` with LRU hit fast-path & latest-frame-wins coalescing."""
        now = time.perf_counter()
        cached: QImage | None = None
        with self._lock:
            if not self._is_open:
                return
            gen = self._generation
            key = (gen, index)
            hit = self._frame_cache.get(key)
            if hit is not None:
                self._frame_cache.move_to_end(key)
                cached = hit
            elif self._inflight:
                self._pending_index = index
                self._pending_t0 = now
                return
            else:
                self._inflight = True
        if cached is not None:
            self.frame_ready.emit(index, cached, 0.0)
            return

        self._dispatch_frame(index, now, gen)

    def _dispatch_frame(self, index: int, t0: float, gen: int) -> None:
        try:
            fut = self._supervisor.send_command("media", "media.frame", {"index": index})
        except Exception as exc:
            logger.warning("Failed to dispatch media.frame(%d): %s", index, exc)
            with self._lock:
                if gen == self._generation:
                    self._inflight = False
                    self._pending_index = None
            return
        fut.add_done_callback(lambda f: self._on_frame_done(f, index, t0, gen))

    def _on_frame_done(
        self,
        fut: Future[Message],
        index: int,
        t0: float,
        gen: int,
    ) -> None:
        try:
            msg = fut.result()
            desc = FrameDescriptor.from_dict(msg.payload)
            with open_shm_frame(desc) as raw_view:
                qimg_tmp = QImage(
                    bytes(raw_view) if not raw_view.c_contiguous else raw_view,
                    desc.w,
                    desc.h,
                    desc.stride,
                    QImage.Format.Format_RGB888,
                ).copy()
            with contextlib.suppress(Exception):
                self._supervisor.send_command("media", "shm.ack", {"shm": desc.shm})

            with self._lock:
                active = gen == self._generation and self._is_open
            if active:
                qimg = qimg_tmp
                with self._lock:
                    if gen == self._generation and self._is_open:
                        ckey = (gen, index)
                        self._frame_cache[ckey] = qimg
                        self._frame_cache.move_to_end(ckey)
                        while len(self._frame_cache) > self._max_cache_entries:
                            self._frame_cache.popitem(last=False)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self.frame_ready.emit(index, qimg, latency_ms)
        except Exception as exc:
            with self._lock:
                active = gen == self._generation and self._is_open
            if active:
                logger.warning("media.frame(%d) failed: %s", index, exc)
        finally:
            next_idx: int | None = None
            next_t0 = 0.0
            with self._lock:
                if gen != self._generation or not self._is_open:
                    self._inflight = False
                    self._pending_index = None
                elif self._pending_index is not None:
                    next_idx = self._pending_index
                    next_t0 = self._pending_t0
                    self._pending_index = None
                else:
                    self._inflight = False
            if next_idx is not None:
                self._dispatch_frame(next_idx, next_t0, gen)

    def close_clip(self) -> None:
        """Close active media clip and cancel any pending coalesced scrub requests."""
        with self._lock:
            self._generation += 1
            self._pending_index = None
            self._inflight = False
            self._frame_cache.clear()
            self._frame_count = 0
            was_open = self._is_open
            self._is_open = False

        if was_open and self._supervisor.is_running("media"):
            with contextlib.suppress(Exception):
                self._supervisor.send_command("media", "media.close", {})
        if was_open:
            self.clip_closed.emit()

    def handle_supervisor_event(self, role: str, msg: Any) -> None:
        """Forward ``worker.crashed`` events for the ``media`` worker to Qt signal."""
        if role == "media" and getattr(msg, "name", None) == "worker.crashed":
            with self._lock:
                self._generation += 1
                self._is_open = False
                self._inflight = False
                self._pending_index = None
                self._frame_cache.clear()
                self._frame_count = 0
            payload = getattr(msg, "payload", {})
            text = str(payload.get("message", "The media process stopped unexpectedly."))
            self.worker_crashed.emit(text)
