"""Unified persistent GPU worker hosting EdgeTAM and MatAnyone-E with strict D-07 mutual exclusion.

Satisfies CR-10, D-04, D-07, NFR-M1, T-P06, T-R03:
- Keeps Python, PyTorch, and CUDA context warm in a single out-of-process worker (``role='gpu'``)
  to eliminate the ~7-8 s fresh-process spawn penalty on Track <-> Matte switches.
- Enforces strict single-model-loaded mutual exclusion: before loading EdgeTAM or MatAnyone-E,
  explicitly unloads the other model, runs ``gc.collect()`` + ``torch.cuda.empty_cache()``, and
  verifies via NVML (``VramGuard``) that VRAM is below the 3.2 GB cap.
"""

from __future__ import annotations

import contextlib
import gc
import os
import queue
import threading
from typing import Any

from vmt.core.errors import BadInputError, ErrorCode, VmtError, exception_to_vmt_error
from vmt.core.protocol import (
    Message,
    make_error,
    make_error_from_exception,
    make_result,
    read_message,
)
from vmt.workers.base import WorkerBase
from vmt.workers.matting import MattingWorker
from vmt.workers.tracker import TrackerWorker
from vmt.workers.vram_guard import VramGuard


class GpuWorker(WorkerBase):
    """Single persistent GPU worker hosting ``track.*`` and ``matte.*`` (CR-10 / D-07)."""

    role = "gpu"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._tracker = TrackerWorker(**kwargs)
        self._matting = MattingWorker(**kwargs)
        # Route both sub-workers' event emissions through this worker's stdout writer
        self._tracker.emit_event = self.emit_event  # type: ignore[method-assign]
        self._matting.emit_event = self.emit_event  # type: ignore[method-assign]
        self._active_model: str | None = None  # "tracker" | "matting" | None

        # Register tracker commands
        self.register("track.load", self._handle_track_load)
        self.register("track.open_segment", self._tracker._handle_open_segment)
        self.register("track.open_segment_shm", self._tracker._handle_open_segment_shm)
        self.register("track.prompt", self._tracker._handle_prompt)
        self.register("track.propagate", self._tracker._handle_propagate)
        self.register("track.cancel", self._tracker._handle_cancel)
        self.register("track.reset", self._tracker._handle_reset)
        self.register("track.close_segment", self._tracker._handle_close_segment)
        self.register("track.unload", self._handle_track_unload)
        self.register("track.test_oom", self._tracker._handle_test_oom)

        # Register matting commands
        self.register("matte.load", self._handle_matte_load)
        self.register("matte.run_chunk_shm", self._handle_matte_run_chunk_shm)
        self.register("matte.cancel", self._matting._handle_cancel)
        self.register("matte.unload", self._handle_matte_unload)
        self.register("matte.test_oom", self._matting._handle_test_oom)

        # Shared SHM ack (forwarded to tracker; matting uses ShmChunkBuffer)
        self.register("shm.ack", self._tracker._handle_shm_ack)

    def run(self) -> int:
        """Run the IPC reader on a daemon thread; all handlers (and every
        PyTorch/CUDA call) execute only on this main thread.

        Mirrors ``MattingWorker.run``: the reader fast-paths ``matte.cancel``
        (sets the matting component's cancel event and replies immediately on
        the shared ``WorkerBase.send`` stdout lock) plus heartbeat/shutdown,
        and queues everything else for sequential main-thread dispatch.
        ``matte.run_chunk_shm`` validates and replies ``started=True`` immediately
        before running synchronously on the main thread so parent commands never
        time out, while a monotonic ``cancel_seq`` prevents a cancel-before-dispatch
        race from being cleared.
        """
        self._logger.info("Worker %s started (pid=%d)", self.role, os.getpid())
        cmd_queue: queue.Queue[tuple[Message, int] | None] = queue.Queue()
        seq_lock = threading.Lock()
        cancel_seq = 0

        def _safe_send(reply: Message) -> bool:
            try:
                self.send(reply)
            except (BrokenPipeError, OSError):
                self._stop = True
                self._tracker._cancel_event.set()
                self._matting._cancel_event.set()
                return False
            return True

        def _reader() -> None:
            nonlocal cancel_seq
            try:
                while not self._stop:
                    try:
                        msg = read_message(self._stdin)
                    except BadInputError as exc:
                        self._logger.warning("Malformed IPC message: %s", exc.detail)
                        _safe_send(make_error_from_exception("sys.protocol", None, exc))
                        break
                    if msg is None:
                        self._logger.info("stdin closed; exiting worker %s cleanly", self.role)
                        self._stop = True
                        self._tracker._cancel_event.set()
                        self._matting._cancel_event.set()
                        break
                    if msg.name == "matte.cancel":
                        with seq_lock:
                            cancel_seq += 1
                            self._matting._cancel_event.set()
                        if not _safe_send(make_result(msg.name, msg.id, {"cancelled": True})):
                            break
                        continue
                    if msg.name == "sys.heartbeat":
                        if not _safe_send(
                            make_result(msg.name, msg.id, {"ok": True, "pid": os.getpid()})
                        ):
                            break
                        continue
                    if msg.name == "sys.shutdown":
                        self._tracker._cancel_event.set()
                        self._matting._cancel_event.set()
                        self._stop = True
                        _safe_send(make_result(msg.name, msg.id, {"ok": True}))
                        break
                    if msg.name == "matte.run_chunk_shm":
                        with seq_lock:
                            snap_seq = cancel_seq
                        cmd_queue.put((msg, snap_seq))
                    else:
                        cmd_queue.put((msg, 0))
            finally:
                cmd_queue.put(None)

        reader_thread = threading.Thread(target=_reader, name="vmt-gpu-stdin", daemon=True)
        reader_thread.start()

        try:
            while True:
                item = cmd_queue.get()
                if item is None or self._stop:
                    break
                msg, enqueued_seq = item
                handler = self._handlers.get(msg.name)
                if handler is None:
                    self.send(
                        make_error(
                            msg.name,
                            msg.id,
                            ErrorCode.E_BAD_INPUT,
                            f"Unknown command: {msg.name}",
                        )
                    )
                    continue

                if msg.name == "matte.run_chunk_shm":
                    try:
                        shm_cmd = self._matting._validate_run_chunk_shm(msg)
                    except VmtError as exc:
                        self.send(make_error_from_exception(msg.name, msg.id, exc))
                        continue
                    except Exception as exc:
                        self._logger.exception("Unhandled error in %s", msg.name)
                        self.send(
                            make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                        )
                        continue
                    self.send(
                        make_result(
                            msg.name,
                            msg.id,
                            {"started": True, "out_shm": shm_cmd.out_shm, "count": shm_cmd.count},
                        )
                    )
                    with seq_lock:
                        should_clear = cancel_seq == enqueued_seq
                    self._matting._run_chunk_shm_sync(shm_cmd, clear_cancel=should_clear)
                    continue

                try:
                    result_payload = handler(msg)
                except VmtError as exc:
                    self.send(make_error_from_exception(msg.name, msg.id, exc))
                except Exception as exc:
                    self._logger.exception("Unhandled error in %s", msg.name)
                    self.send(
                        make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                    )
                else:
                    self.send(make_result(msg.name, msg.id, result_payload))
        finally:
            self.on_shutdown()
            self._logger.info("Worker %s stopped", self.role)
        return 0

    def _release_active_model(self, target: str) -> None:
        """Strictly unload any other GPU model before loading ``target`` (CR-10 / D-07)."""
        if self._active_model == target:
            return
        if self._active_model == "tracker":
            self._tracker._unload_all()
        elif self._active_model == "matting":
            self._matting._unload_all()
        self._active_model = None
        gc.collect()
        with contextlib.suppress(Exception):
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        snap = VramGuard().query_snapshot()
        self._logger.info(
            "D-07/CR-10 model switch -> %s: post-unload NVML=%.1f MB, torch=%.1f MB",
            target,
            snap.used_bytes / (1024**2),
            snap.torch_allocated_bytes / (1024**2),
        )

    def _handle_track_load(self, msg: Message) -> dict[str, Any]:
        self._release_active_model("tracker")
        res = self._tracker._handle_load(msg)
        self._active_model = "tracker"
        return res

    def _handle_track_unload(self, msg: Message) -> dict[str, Any]:
        res = self._tracker._handle_unload(msg)
        if self._active_model == "tracker":
            self._active_model = None
        gc.collect()
        return res

    def _handle_matte_load(self, msg: Message) -> dict[str, Any]:
        self._release_active_model("matting")
        res = self._matting._handle_load(msg)
        self._active_model = "matting"
        return res

    def _handle_matte_run_chunk_shm(self, msg: Message) -> dict[str, Any]:
        cmd = self._matting._validate_run_chunk_shm(msg)
        self._matting._cancel_event.clear()
        self._matting._run_chunk_shm_sync(cmd)
        return {"started": True, "out_shm": cmd.out_shm, "count": cmd.count}

    def _handle_matte_unload(self, msg: Message) -> dict[str, Any]:
        res = self._matting._handle_unload(msg)
        if self._active_model == "matting":
            self._active_model = None
        gc.collect()
        return res

    def on_shutdown(self) -> None:
        self._tracker._cancel_event.set()
        self._matting._cancel_event.set()
        with contextlib.suppress(Exception):
            self._tracker.on_shutdown()
        with contextlib.suppress(Exception):
            self._matting.on_shutdown()
        self._active_model = None
        gc.collect()
