"""Out-of-process export worker (M2-02..M2-13, docs/04 §2.4, FR-E01..E07).

Handles ``export.start``, ``export.frame``, ``export.finish``, and ``export.abort``
over binary stdio IPC + shared memory, enforcing disk-space preflight,
atomic ``.partial`` writes, and cooperative cancel cleanup.
"""

from __future__ import annotations

import contextlib
import time
from pathlib import Path
from typing import Any

from stridit.core.errors import BadInputError
from stridit.core.ipc_schemas import req_int as _req_int
from stridit.core.ipc_schemas import req_str as _req_str
from stridit.core.protocol import Message
from stridit.core.shm import (
    MAX_UNACKED_BLOCKS,
    FrameDescriptor,
    ShmChunkBuffer,
    open_shm_frame,
)
from stridit.pipeline.exporter import ExportConfig, ExportMode, ExportSession
from stridit.pipeline.presets import (
    DEFAULT_RESERVE_BYTES,
    check_free_space,
    estimate_export,
    validate_destination,
)
from stridit.workers.base import WorkerBase

_PROGRESS_THROTTLE_S = 0.1


class ExportWorker(WorkerBase):
    """FFmpeg streaming export worker."""

    role = "export"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._session: ExportSession | None = None
        self._started_at: float = 0.0
        self._last_progress_t: float = 0.0
        self._total_frames: int = 0
        self._ring_buf: ShmChunkBuffer | None = None
        self._ring_slots: int = 0
        self._ring_slot_bytes: int = 0

        self.register("export.start", self._handle_start)
        self.register("export.frame", self._handle_frame)
        self.register("export.frame_slot", self._handle_frame_slot)
        self.register("export.finish", self._handle_finish)
        self.register("export.abort", self._handle_abort)

    def _close_ring(self) -> None:
        if self._ring_buf is not None:
            with contextlib.suppress(Exception):
                self._ring_buf.close()
            self._ring_buf = None
        self._ring_slots = 0
        self._ring_slot_bytes = 0

    def _abort_active(self) -> None:
        self._close_ring()
        if self._session is not None:
            with contextlib.suppress(Exception):
                self._session.abort()
            self._session = None

    def _handle_start(self, msg: Message) -> dict[str, Any]:
        self._abort_active()
        p = msg.payload

        mode_raw = p.get("mode", "matte")
        if mode_raw not in ("matte", "composite", "alpha_video"):
            raise BadInputError(f"Invalid export mode: {mode_raw!r}")
        mode: ExportMode = mode_raw

        preset = str(p.get("preset") or "prores422hq_gray")
        dest = Path(_req_str(p, "dest"))
        w = _req_int(p, "w")
        h = _req_int(p, "h")
        fps_num = _req_int(p, "fps_num")
        fps_den = _req_int(p, "fps_den")
        frame_count = _req_int(p, "frame_count")
        overwrite = bool(p.get("overwrite", False))
        prefer_nvenc = bool(p.get("prefer_nvenc", True))

        raw_src = p.get("source_path")
        source_path = Path(raw_src) if isinstance(raw_src, str) and raw_src.strip() else None

        raw_tc = p.get("timecode")
        timecode = raw_tc.strip() if isinstance(raw_tc, str) and raw_tc.strip() else None

        raw_sar = p.get("sample_aspect_ratio")
        sar = raw_sar.strip() if isinstance(raw_sar, str) and raw_sar.strip() else None

        raw_color = p.get("color_tags")
        color_tags = raw_color if isinstance(raw_color, dict) else None

        raw_audio_codec = p.get("source_audio_codec")
        source_audio_codec = (
            raw_audio_codec.strip()
            if isinstance(raw_audio_codec, str) and raw_audio_codec.strip()
            else None
        )

        raw_reserve = p.get("reserve_bytes", DEFAULT_RESERVE_BYTES)
        reserve_bytes = (
            raw_reserve
            if isinstance(raw_reserve, int) and not isinstance(raw_reserve, bool)
            else DEFAULT_RESERVE_BYTES
        )

        validate_destination(dest, source_path=source_path, overwrite=overwrite)
        fps_float = fps_num / float(fps_den) if fps_den > 0 else 24.0
        est = estimate_export(preset, w, h, frame_count, fps=fps_float, mode=mode)
        space = check_free_space(dest.parent, est.bytes_est, reserve_bytes=reserve_bytes)

        cfg = ExportConfig(
            mode=mode,
            preset=preset,
            dest=dest,
            w=w,
            h=h,
            fps_num=fps_num,
            fps_den=fps_den,
            frame_count=frame_count,
            source_path=source_path,
            timecode=timecode,
            color_tags=color_tags,
            sample_aspect_ratio=sar,
            source_audio_codec=source_audio_codec,
            overwrite=overwrite,
            prefer_nvenc=prefer_nvenc,
        )
        session = ExportSession(cfg)
        partial_path = session.start()

        self._session = session
        self._started_at = time.perf_counter()
        self._last_progress_t = 0.0
        self._total_frames = frame_count

        # Optional persistent bounded SHM ring negotiated by sender (<= MAX_UNACKED_BLOCKS).
        raw_ring = p.get("ring_shm")
        if isinstance(raw_ring, str) and raw_ring.strip():
            slots = _req_int(p, "ring_slots")
            slot_bytes = _req_int(p, "slot_bytes")
            if slots < 1 or slots > MAX_UNACKED_BLOCKS or slot_bytes < 1:
                raise BadInputError(
                    f"Invalid export ring config: slots={slots}, slot_bytes={slot_bytes}"
                )
            self._ring_buf = ShmChunkBuffer(raw_ring.strip(), create=False)
            self._ring_slots = slots
            self._ring_slot_bytes = slot_bytes

        return {
            "partial_path": str(partial_path),
            "estimated_bytes": est.bytes_est,
            "warning": space.warning,
        }

    def _maybe_emit_progress(self, done: int, total: int, encode_ms: float) -> None:
        now = time.perf_counter()
        if done > 1 and done < total and (now - self._last_progress_t) < _PROGRESS_THROTTLE_S:
            return
        self._last_progress_t = now
        elapsed = max(1e-6, now - self._started_at)
        eta_s = max(0.0, (elapsed / done) * (total - done)) if done > 0 else 0.0
        self.emit_event(
            "progress",
            {
                "job": "export",
                "done": done,
                "total": total,
                "eta_s": eta_s,
                "stage_ms": {"decode": 0.0, "gpu": 0.0, "post": 0.0, "encode": encode_ms},
            },
        )

    def _handle_frame(self, msg: Message) -> dict[str, Any]:
        if self._session is None:
            raise BadInputError("No active export session")
        index = _req_int(msg.payload, "index")
        raw_desc = msg.payload.get("frame")
        if not isinstance(raw_desc, dict):
            raise BadInputError("export.frame requires a 'frame' descriptor dict")
        desc = FrameDescriptor.from_dict(raw_desc)

        t0 = time.perf_counter()
        with open_shm_frame(desc) as raw_view:
            self._session.write_frame(raw_view)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        self._maybe_emit_progress(
            self._session.frames_written, max(1, self._total_frames), encode_ms
        )
        return {"ack": desc.shm, "index": index}

    def _handle_frame_slot(self, msg: Message) -> dict[str, Any]:
        if self._session is None or self._ring_buf is None:
            raise BadInputError("No active export ring session")
        index = _req_int(msg.payload, "index")
        slot = _req_int(msg.payload, "slot")
        nbytes = _req_int(msg.payload, "nbytes")
        if slot < 0 or slot >= self._ring_slots or nbytes <= 0 or nbytes > self._ring_slot_bytes:
            raise BadInputError(f"Invalid export ring slot={slot}, nbytes={nbytes}")
        offset = slot * self._ring_slot_bytes
        t0 = time.perf_counter()
        view = self._ring_buf.buf[offset : offset + nbytes]
        try:
            self._session.write_frame(view)
        finally:
            view.release()
        encode_ms = (time.perf_counter() - t0) * 1000.0
        self._maybe_emit_progress(
            self._session.frames_written, max(1, self._total_frames), encode_ms
        )
        return {"ack_slot": slot, "index": index}

    def _handle_finish(self, _msg: Message) -> dict[str, Any]:
        if self._session is None:
            raise BadInputError("No active export session")
        self._close_ring()
        session = self._session
        self._session = None
        final_path, total_bytes, frames = session.finish()
        return {"path": str(final_path), "bytes": total_bytes, "frames": frames}

    def _handle_abort(self, _msg: Message) -> dict[str, Any]:
        self._abort_active()
        return {}

    def on_shutdown(self) -> None:
        self._abort_active()
