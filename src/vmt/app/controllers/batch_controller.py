"""Batch render queue controller: drives BatchQueueStore jobs via MainWindow phases (v0.4).

Owns the Qt-side state machine only: a ``BatchController`` lives on the Qt
main thread, starts project-load / matting / export phases through the
existing controllers, and advances purely from MainWindow signals via
``QTimer.singleShot(0, ...)`` scheduling. The persistent ``BatchQueueRunner``
is NOT used on this path; every transition is persisted through
``BatchQueueStore`` ``mark_*`` helpers. No worker threads are spawned here.
"""

from __future__ import annotations

import contextlib
import logging
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer, Signal

from vmt.app.export_dialog import ExportRequest
from vmt.pipeline.batch_queue import BatchJob, BatchQueueStore
from vmt.pipeline.presets import default_output_name

if TYPE_CHECKING:
    from vmt.app.main_window import MainWindow

logger = logging.getLogger(__name__)


class _Phase(StrEnum):
    IDLE = "idle"
    LOADING_PROJECT = "loading_project"
    MATTING = "matting"
    EXPORTING = "exporting"


class BatchController(QObject):
    """Sequential batch driver over :class:`BatchQueueStore` (main-thread only)."""

    queue_changed = Signal()
    job_updated = Signal(str)
    batch_state_changed = Signal(bool)

    def __init__(
        self,
        win: MainWindow | None = None,
        store: BatchQueueStore | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._win = win
        self._store = store if store is not None else BatchQueueStore()
        self._phase = _Phase.IDLE
        self._queue_active = False
        self._active_job_id: str | None = None
        self._active_run_id: int | None = None
        self._stop_requested = False
        self._cancel_requested_current = False
        self._load_polls = 0
        self._last_progress = 0.0
        self._prev_show_error_dialogs: bool | None = None
        self._connected_phases: set[str] = set()
        self.project_ctrl = getattr(win, "project_ctrl", None) if win is not None else None
        self.matte_ctrl = getattr(win, "matte_ctrl", None) if win is not None else None
        self.export_ctrl = getattr(win, "export_ctrl", None) if win is not None else None
        self.job_state = getattr(win, "job_state", None) if win is not None else None

    # -- public API ---------------------------------------------------------

    @property
    def store(self) -> BatchQueueStore:
        return self._store

    @property
    def is_running(self) -> bool:
        return self._queue_active or self._phase is not _Phase.IDLE

    @property
    def phase(self) -> _Phase:
        return self._phase

    def start_queue(self) -> bool:
        if self.is_running:
            return False
        if self._win is not None and getattr(self.job_state, "is_busy", False):
            return False
        self._queue_active = True
        if (
            self._win is not None
            and hasattr(self._win, "_show_error_dialogs")
            and self._prev_show_error_dialogs is None
        ):
            self._prev_show_error_dialogs = bool(self._win._show_error_dialogs)
            self._win._show_error_dialogs = False
        self._stop_requested = False
        self._cancel_requested_current = False
        self.batch_state_changed.emit(True)
        QTimer.singleShot(0, self._advance)
        return True

    def shutdown(self) -> None:
        """Stop any in-flight batch run, disconnect signals, and restore modal flag."""
        self._stop_requested = True
        if self.is_running:
            self._cancel_requested_current = True
            self._cancel_active()
        self._disconnect_all_phase_signals()
        self._queue_active = False
        self._clear_active()
        if (
            self._win is not None
            and hasattr(self._win, "_show_error_dialogs")
            and self._prev_show_error_dialogs is not None
        ):
            self._win._show_error_dialogs = self._prev_show_error_dialogs
        self._prev_show_error_dialogs = None

    def cancel_current(self) -> None:
        if self._phase is _Phase.IDLE:
            return
        self._cancel_requested_current = True
        self._cancel_active()

    def cancel_all(self) -> None:
        self._stop_requested = True
        if self._phase is _Phase.IDLE:
            self._finish_queue()
            return
        self._cancel_requested_current = True
        self._cancel_active()

    # -- queue mutation pass-throughs (dialog-facing; persist via store) ------

    def add_job(self, job: BatchJob) -> BatchJob:
        stored = self._store.add_job(job)
        self.job_updated.emit(stored.job_id)
        self.queue_changed.emit()
        return stored

    def remove_job(self, job_id: str) -> bool:
        removed = self._store.remove_job(job_id)
        if removed:
            self.job_updated.emit(job_id)
            self.queue_changed.emit()
        return removed

    def move_up(self, job_id: str) -> BatchJob:
        jobs = self._store.list_jobs()
        idx = next((i for i, j in enumerate(jobs) if j.job_id == job_id), None)
        if idx is None:
            raise KeyError(f"Unknown batch job id: {job_id!r}")
        moved = self._store.move_job(job_id, idx - 1)
        self.job_updated.emit(moved.job_id)
        self.queue_changed.emit()
        return moved

    def move_down(self, job_id: str) -> BatchJob:
        jobs = self._store.list_jobs()
        idx = next((i for i, j in enumerate(jobs) if j.job_id == job_id), None)
        if idx is None:
            raise KeyError(f"Unknown batch job id: {job_id!r}")
        moved = self._store.move_job(job_id, idx + 1)
        self.job_updated.emit(moved.job_id)
        self.queue_changed.emit()
        return moved

    def retry_job(self, job_id: str) -> BatchJob:
        retried = self._store.retry_job(job_id)
        self.job_updated.emit(retried.job_id)
        self.queue_changed.emit()
        return retried

    def clear_finished(self) -> int:
        removed = self._store.clear_finished()
        if removed:
            self.queue_changed.emit()
        return removed

    # -- overridable phase starters (tests substitute these) -----------------

    def _start_load(self, job: BatchJob) -> bool:
        if self._win is None or self.project_ctrl is None:
            return False
        self._connect_load_signals()
        # Sync parse + relink suppressed (resolver None -> fail, never modal);
        # media open itself remains async via MediaBridge clip_opened.
        return bool(
            self.project_ctrl.load_project_file(
                Path(job.project_path), relink_resolver=lambda _proj: None
            )
        )

    def _start_matting(self, job: BatchJob) -> bool:
        if self._win is None or self.matte_ctrl is None:
            return False
        self._connect_matte_signals()
        if job.layer_scope in ("combined", "separate"):
            job_id = self.matte_ctrl.start_matting(refine_all_layers=True)
        elif job.target_obj_ids:
            job_id = self.matte_ctrl.start_matting(obj_id=job.target_obj_ids[0])
        else:
            job_id = self.matte_ctrl.start_matting()
        if not job_id:
            return False
        self._active_run_id = getattr(self._win, "_active_matte_run_id", None)
        return True

    def _start_export(self, job: BatchJob) -> bool:
        if self._win is None or self.export_ctrl is None:
            return False
        request = self._build_export_request(job)
        if request is None:
            return False
        self._connect_export_signals()
        result = self.export_ctrl.start_export(request)
        return bool(result)

    def _cancel_active(self) -> None:
        if self._win is not None:
            with contextlib.suppress(Exception):
                self._win.cancel_active_job()

    def _build_export_request(self, job: BatchJob) -> ExportRequest | None:
        win = self._win
        if win is None:
            return None
        info = getattr(win, "current_source_info", None) or {}
        source_path = Path(str(info.get("path") or job.project_path))
        dest = Path(job.output_dir) / default_output_name(source_path, job.preset_id, mode=job.mode)
        config = getattr(win, "config", None)
        quality = str(getattr(config, "quality_default", "final") or "final")
        budget_mp = float(getattr(config, "matting_budget_mp", 0.42) or 0.42)
        tools_panel = getattr(win, "tools_panel", None)
        if tools_panel is not None and hasattr(tools_panel, "selected_matting_budget_mp"):
            budget_mp = float(tools_panel.selected_matting_budget_mp())
        return ExportRequest(
            mode=job.mode,
            preset=job.preset_id,
            dest=dest,
            start_frame=0,
            frame_count=int(info.get("frame_count") or 0),
            overwrite=True,
            quality=quality,
            matting_budget_mp=budget_mp,
            alpha_mode=job.alpha_mode,
            defringe_enabled=job.defringe_enabled,
            layer_scope=job.layer_scope,
            target_obj_ids=tuple(job.target_obj_ids),
            active_obj_id=int(getattr(win, "_active_obj_id", 1) or 1),
        )

    # -- signal wiring -------------------------------------------------------

    def _connect_load_signals(self) -> None:
        if "load" in self._connected_phases:
            self._disconnect_load_signals()
        win = self._win
        if win is None:
            return
        bridge = getattr(win, "media_bridge", None)
        if bridge is not None and hasattr(bridge, "clip_opened"):
            bridge.clip_opened.connect(self._on_clip_opened)
        if bridge is not None and hasattr(bridge, "clip_open_failed"):
            bridge.clip_open_failed.connect(self._on_load_failed)
        failed_sig = getattr(win, "_project_load_failed_sig", None)
        if failed_sig is not None:
            failed_sig.connect(self._on_load_failed)
        self._connected_phases.add("load")

    def _disconnect_load_signals(self) -> None:
        if "load" not in self._connected_phases:
            return
        self._connected_phases.discard("load")
        win = self._win
        if win is None:
            return
        bridge = getattr(win, "media_bridge", None)
        if bridge is not None and hasattr(bridge, "clip_opened"):
            self._disconnect(bridge.clip_opened, self._on_clip_opened)
        if bridge is not None and hasattr(bridge, "clip_open_failed"):
            self._disconnect(bridge.clip_open_failed, self._on_load_failed)
        failed_sig = getattr(win, "_project_load_failed_sig", None)
        if failed_sig is not None:
            self._disconnect(failed_sig, self._on_load_failed)

    def _connect_matte_signals(self) -> None:
        if "matte" in self._connected_phases:
            self._disconnect_matte_signals()
        win = self._win
        if win is None:
            return
        win._matte_done_sig.connect(self._on_matte_done)
        win._matte_failed_sig.connect(self._on_matte_failed)
        win._matte_progress_sig.connect(self._on_matte_progress)
        self._connected_phases.add("matte")

    def _disconnect_matte_signals(self) -> None:
        if "matte" not in self._connected_phases:
            return
        self._connected_phases.discard("matte")
        win = self._win
        if win is None:
            return
        if (sig := getattr(win, "_matte_done_sig", None)) is not None:
            self._disconnect(sig, self._on_matte_done)
        if (sig := getattr(win, "_matte_failed_sig", None)) is not None:
            self._disconnect(sig, self._on_matte_failed)
        if (sig := getattr(win, "_matte_progress_sig", None)) is not None:
            self._disconnect(sig, self._on_matte_progress)

    def _connect_export_signals(self) -> None:
        if "export" in self._connected_phases:
            self._disconnect_export_signals()
        win = self._win
        if win is None:
            return
        win._export_done_sig.connect(self._on_export_done)
        win._export_failed_sig.connect(self._on_export_failed)
        win._export_cancelled_sig.connect(self._on_export_cancelled)
        win._export_progress_sig.connect(self._on_export_progress)
        self._connected_phases.add("export")

    def _disconnect_export_signals(self) -> None:
        if "export" not in self._connected_phases:
            return
        self._connected_phases.discard("export")
        win = self._win
        if win is None:
            return
        if (sig := getattr(win, "_export_done_sig", None)) is not None:
            self._disconnect(sig, self._on_export_done)
        if (sig := getattr(win, "_export_failed_sig", None)) is not None:
            self._disconnect(sig, self._on_export_failed)
        if (sig := getattr(win, "_export_cancelled_sig", None)) is not None:
            self._disconnect(sig, self._on_export_cancelled)
        if (sig := getattr(win, "_export_progress_sig", None)) is not None:
            self._disconnect(sig, self._on_export_progress)

    def _disconnect_all_phase_signals(self) -> None:
        self._disconnect_load_signals()
        self._disconnect_matte_signals()
        self._disconnect_export_signals()

    @staticmethod
    def _disconnect(signal: Any, slot: Any) -> None:
        with contextlib.suppress(RuntimeError, TypeError):
            signal.disconnect(slot)

    # -- state machine --------------------------------------------------------

    def _advance(self) -> None:
        if self._phase is not _Phase.IDLE and self._active_job_id is not None:
            return  # a phase is in flight; its completion handler re-schedules
        if self._stop_requested:
            self._finish_queue()
            return
        pending = [j for j in self._store.list_jobs() if j.status == "pending"]
        if not pending:
            self._finish_queue()
            return
        job = pending[0]
        self._active_job_id = job.job_id
        self._cancel_requested_current = False
        self._active_run_id = None
        self._last_progress = 0.0
        if not Path(job.project_path).is_file():
            updated = self._store.mark_failed(
                job.job_id, f"Project file not found: {job.project_path}"
            )
            self._emit_job(updated.job_id)
            self._active_job_id = None
            QTimer.singleShot(0, self._advance)
            return
        running = self._store.mark_running(job.job_id)
        self._emit_job(running.job_id)
        self._phase = _Phase.LOADING_PROJECT
        self._load_polls = 0
        try:
            started = self._start_load(job)
        except Exception as exc:
            logger.exception("batch load starter raised for job %s", job.job_id)
            self._fail_current(str(exc) or repr(exc))
            return
        if not started:
            reason = ""
            if self._win is not None:
                reason = str(getattr(self._win, "last_error_message", "") or "")
            self._disconnect_load_signals()
            self._fail_current(reason or "Project load failed")
            return
        self._check_load_ready()

    def _check_load_ready(self) -> None:
        if self._phase is not _Phase.LOADING_PROJECT or self._active_job_id is None:
            return
        if self._cancel_requested_current or self._stop_requested:
            self._disconnect_load_signals()
            self._cancel_current_job()
            return
        if self._is_project_ready():
            self._disconnect_load_signals()
            job = self._store.get_job(self._active_job_id)
            if job is None:
                self._clear_active()
                QTimer.singleShot(0, self._advance)
                return
            self._store.update_progress(job.job_id, 0.05)
            self._emit_job(job.job_id)
            if job.mode == "matte" and job.batch_mode == "matte_and_export":
                self._begin_matting(job)
            else:
                self._begin_export(job)
            return
        self._load_polls += 1
        if self._load_polls > 1200:
            self._disconnect_load_signals()
            self._fail_current("Project load timed out")
            return
        QTimer.singleShot(10, self._check_load_ready)

    def _is_project_ready(self) -> bool:
        if self._win is None:
            return True  # test-mode: starter completion is the readiness signal
        return bool(
            getattr(self._win, "current_source_info", None)
            and getattr(self._win, "_mask_store", None) is not None
            and getattr(self._win, "_pending_project", None) is None
        )

    def _begin_matting(self, job: BatchJob) -> None:
        self._phase = _Phase.MATTING
        try:
            started = self._start_matting(job)
        except Exception as exc:
            logger.exception("batch matting starter raised for job %s", job.job_id)
            self._fail_current(str(exc) or repr(exc), disconnect_matte=True)
            return
        if started:
            # Capture here (not only in the real starter) so substituted
            # starters that set win._active_matte_run_id also engage filtering.
            self._active_run_id = getattr(self._win, "_active_matte_run_id", None)
        if not started:
            reason = ""
            if self._win is not None:
                reason = str(getattr(self._win, "last_error_message", "") or "")
            self._fail_current(reason or "Matting unavailable", disconnect_matte=True)

    def _begin_export(self, job: BatchJob) -> None:
        self._phase = _Phase.EXPORTING
        try:
            started = self._start_export(job)
        except Exception as exc:
            logger.exception("batch export starter raised for job %s", job.job_id)
            self._fail_current(str(exc) or repr(exc), disconnect_export=True)
            return
        if not started:
            self._fail_current("Export failed to start", disconnect_export=True)

    # -- completion handlers (connected to win signals; called directly in tests)

    def _on_clip_opened(self, info: dict[str, Any]) -> None:
        self._check_load_ready()

    def _on_load_failed(self, title: str, message: str) -> None:
        if self._phase is not _Phase.LOADING_PROJECT:
            return
        self._disconnect_load_signals()
        if self._cancel_requested_current or self._stop_requested:
            self._cancel_current_job()
        else:
            self._fail_current(f"{title}: {message}" if title else message)

    def _on_matte_progress(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        if self._phase is not _Phase.MATTING or run_id != self._active_run_id:
            return
        frac = done / max(1, total)
        self._set_progress(0.5 * frac)

    def _on_matte_done(self, run_id: int, count: int, cancelled: bool) -> None:
        if self._phase is not _Phase.MATTING or run_id != self._active_run_id:
            return
        self._disconnect_matte_signals()
        if cancelled or self._cancel_requested_current or self._stop_requested:
            self._cancel_current_job()
            return
        job = self._active_job()
        if job is None:
            self._clear_active()
            QTimer.singleShot(0, self._advance)
            return
        self._begin_export(job)

    def _on_matte_failed(self, run_id: int, title: str, message: str) -> None:
        if self._phase is not _Phase.MATTING or run_id != self._active_run_id:
            return
        self._disconnect_matte_signals()
        if self._cancel_requested_current or self._stop_requested:
            self._cancel_current_job()
        else:
            self._fail_current(f"{title}: {message}" if title else message)

    def _on_export_progress(self, done: int, total: int, eta_text: str) -> None:
        if self._phase is not _Phase.EXPORTING:
            return
        job = self._active_job()
        frac = done / max(1, total)
        if job is not None and job.mode == "matte" and job.batch_mode == "matte_and_export":
            self._set_progress(0.5 + 0.5 * frac)
        else:
            self._set_progress(frac)

    def _on_export_done(self, final_path: str) -> None:
        if self._phase is not _Phase.EXPORTING:
            return
        self._disconnect_export_signals()
        if self._cancel_requested_current or self._stop_requested:
            self._cancel_current_job()
            return
        job = self._active_job()
        outputs = self._export_outputs(job, final_path)
        if job is not None:
            updated = self._store.mark_completed(job.job_id, outputs)
            self._emit_job(updated.job_id)
        self._clear_active()
        QTimer.singleShot(0, self._advance)

    def _on_export_failed(self, title: str, message: str) -> None:
        if self._phase is not _Phase.EXPORTING:
            return
        self._disconnect_export_signals()
        if self._cancel_requested_current or self._stop_requested:
            self._cancel_current_job()
        else:
            self._fail_current(f"{title}: {message}" if title else message)

    def _on_export_cancelled(self) -> None:
        if self._phase is not _Phase.EXPORTING:
            return
        self._disconnect_export_signals()
        self._cancel_current_job()

    # -- helpers ---------------------------------------------------------------

    def _active_job(self) -> BatchJob | None:
        if self._active_job_id is None:
            return None
        return self._store.get_job(self._active_job_id)

    def _emit_job(self, job_id: str) -> None:
        self.job_updated.emit(job_id)
        self.queue_changed.emit()

    def _set_progress(self, value: float) -> None:
        if self._active_job_id is None:
            return
        clamped = min(1.0, max(0.0, float(value)))
        if abs(clamped - self._last_progress) < 0.005:
            return
        self._last_progress = clamped
        updated = self._store.update_progress(self._active_job_id, clamped)
        self._emit_job(updated.job_id)

    def _export_outputs(self, job: BatchJob | None, final_path: str) -> list[str]:
        dest = Path(final_path)
        if dest.is_dir():
            return [str(p) for p in sorted(dest.iterdir()) if p.is_file()]
        return [final_path]

    def _clear_active(self) -> None:
        self._active_job_id = None
        self._active_run_id = None
        self._cancel_requested_current = False
        self._phase = _Phase.IDLE

    def _fail_current(
        self,
        message: str,
        *,
        disconnect_matte: bool = False,
        disconnect_export: bool = False,
    ) -> None:
        del disconnect_matte, disconnect_export
        self._disconnect_all_phase_signals()
        job_id = self._active_job_id
        if job_id is not None:
            updated = self._store.mark_failed(job_id, message)
            self._emit_job(updated.job_id)
        self._clear_active()
        QTimer.singleShot(0, self._advance)

    def _cancel_current_job(self) -> None:
        self._disconnect_all_phase_signals()
        job_id = self._active_job_id
        if job_id is not None:
            updated = self._store.mark_cancelled(job_id)
            self._emit_job(updated.job_id)
        self._clear_active()
        QTimer.singleShot(0, self._advance)

    def _finish_queue(self) -> None:
        self._disconnect_all_phase_signals()
        self._queue_active = False
        self._clear_active()
        if self._win is not None and hasattr(self._win, "_show_error_dialogs"):
            restore = (
                True if self._prev_show_error_dialogs is None else self._prev_show_error_dialogs
            )
            self._win._show_error_dialogs = restore
        self._prev_show_error_dialogs = None
        self.batch_state_changed.emit(False)
        self.queue_changed.emit()
