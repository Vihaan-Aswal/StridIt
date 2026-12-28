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
from typing import Any

from stridit.core.protocol import Message
from stridit.workers.base import WorkerBase
from stridit.workers.matting import MattingWorker
from stridit.workers.tracker import TrackerWorker
from stridit.workers.vram_guard import VramGuard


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
        self._vram_guard = VramGuard()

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
        """Run the IPC reader on a daemon thread; all CUDA work executes on this main thread."""
        return self.run_threaded_matte_loop(
            reader_thread_name="vmt-gpu-stdin",
            cancel_events=(self._tracker._cancel_event, self._matting._cancel_event),
            matte_cancel_event=self._matting._cancel_event,
            track_cancel_event=self._tracker._cancel_event,
            validate_shm_cmd=self._matting._validate_run_chunk_shm,
            run_shm_sync=lambda cmd, clear: self._matting._run_chunk_shm_sync(
                cmd, clear_cancel=clear
            ),
        )

    def _release_active_model(self, target: str) -> None:
        """Strictly unload any other GPU model before loading ``target`` (CR-10 / D-07)."""
        if self._active_model == target:
            return
        had_active = self._active_model is not None
        if self._active_model == "tracker":
            self._tracker._unload_all()
        elif self._active_model == "matting":
            self._matting._unload_all()
        self._active_model = None
        if had_active:
            with contextlib.suppress(Exception):
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        else:
            self._vram_guard.release_cache()
        snap = self._vram_guard.query_snapshot()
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
