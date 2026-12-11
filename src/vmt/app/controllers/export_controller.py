"""Export dialog, streaming ExportWorker job, and status bar lifecycle (v0.2-A)."""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from vmt.app.export_dialog import ExportDialog, ExportRequest
from vmt.core.errors import (
    CancelledError,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from vmt.core.jobs import JobContext
from vmt.core.shm import PixelFormat, ShmSenderChannel
from vmt.pipeline.presets import select_export_frame_rate

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from vmt.app.main_window import MainWindow


class ExportController:
    """Export dialog, streaming ExportWorker job, and status bar lifecycle (v0.2-A)."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def _on_export_dialog(self) -> None:
        if self._win.current_source_info is None:
            return
        dlg = ExportDialog(
            self._win.current_source_info,
            in_frame=self._win.in_frame,
            out_frame=self._win.out_frame,
            default_preset=self._win.config.matte_preset_default,
            default_quality=self._win.config.quality_default,
            default_budget_mp=self._win.tools_panel.selected_matting_budget_mp(),
            parent=self._win,
        )
        if dlg.exec() == ExportDialog.DialogCode.Accepted and dlg.request is not None:
            self._win.start_export(dlg.request)

    def start_export(
        self,
        request: ExportRequest,
        *,
        frame_provider: Callable[[int, int, int, str], bytes] | None = None,
    ) -> str:
        """Queue an asynchronous export job on ``JobManager`` + ``ExportWorker`` (M2-11, FR-Y08)."""
        if self._win.current_source_info is None or self._win._active_session is None:
            raise RuntimeError("No open clip session for export")

        info = dict(self._win.current_source_info)
        session = self._win._active_session
        w = int(info["display_w"])
        h = int(info["display_h"])
        fps_num, fps_den = select_export_frame_rate(info)
        fmt: PixelFormat = (
            "gray8"
            if request.mode == "matte"
            else ("rgb24" if request.mode == "composite" else "rgba32")
        )

        def _default_provider(idx: int, fw: int, fh: int, pfmt: str) -> bytes:
            if pfmt == "gray8" and self._win._mask_store is not None:
                if request.quality == "final":
                    alpha = self._win._mask_store.get_alpha(idx)
                    if alpha is not None:
                        if alpha.shape != (fh, fw):
                            up = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_CUBIC)
                            return np.ascontiguousarray(up, dtype=np.uint8).tobytes()
                        return alpha.tobytes()
                stored = self._win._mask_store.get_mask(idx)
                if stored is not None:
                    if stored.shape != (fh, fw):
                        up = cv2.resize(stored, (fw, fh), interpolation=cv2.INTER_LINEAR)
                        return np.ascontiguousarray(up, dtype=np.uint8).tobytes()
                    return stored.tobytes()
            bpp = 1 if pfmt == "gray8" else (3 if pfmt == "rgb24" else 4)
            return bytes([255]) * (fw * fh * bpp)

        provider = frame_provider if frame_provider is not None else _default_provider

        self._win.last_error_message = None
        self._win.last_export_path = None
        self._win.export_progress_bar.setRange(0, max(1, request.frame_count))
        self._win.export_progress_bar.setValue(0)
        self._win.export_progress_bar.setVisible(True)
        self._win.cancel_job_btn.setText("Cancel")
        self._win.cancel_job_btn.setEnabled(True)
        self._win.cancel_job_btn.setVisible(True)
        self._win.jobs_label.setText(f"JOBS: Exporting {request.dest.name} (0%)")

        def _force_cancel() -> None:
            if self._win.supervisor.is_running("matting"):
                self._win._force_stop_matting_worker()
            if self._win.supervisor.is_running("export"):
                try:
                    self._win.supervisor.send_command("export", "export.abort", {}).result(
                        timeout=0.8
                    )
                except Exception:
                    with contextlib.suppress(Exception):
                        self._win.supervisor.stop_worker("export", timeout=0.4)

        def _run_export(ctx: JobContext) -> None:
            partial_path: Path | None = None
            t0 = time.perf_counter()
            emitted = False
            try:
                # Auto-refine tracked frames when Final Quality is selected and alpha is absent
                if (
                    request.quality == "final"
                    and frame_provider is None
                    and self._win._mask_store is not None
                    and self._win.hardware.ai_ready
                ):
                    end_f = request.start_frame + request.frame_count - 1
                    needs_matte = any(
                        not self._win._mask_store.has_alpha(f)
                        and (m := self._win._mask_store.get_mask(f)) is not None
                        and int(np.count_nonzero(m)) > 0
                        for f in range(request.start_frame, end_f + 1)
                    )
                    if needs_matte:
                        self._win._status_msg_sig.emit("JOBS: Refining matte (Final Quality)...")
                        _cnt, cancelled_matte = self._win._run_matting_range_blocking(
                            ctx,
                            session,
                            self._win._mask_store,
                            request.start_frame,
                            end_f,
                            w,
                            h,
                            request.matting_budget_mp,
                        )
                        if cancelled_matte or ctx.cancelled:
                            raise CancelledError("Export cancelled during matting")

                if not self._win.supervisor.is_running("export"):
                    self._win.supervisor.start_worker("export", handshake_timeout=10.0)
                start_res = self._win.supervisor.send_command(
                    "export",
                    "export.start",
                    {
                        "mode": request.mode,
                        "preset": request.preset,
                        "dest": str(request.dest),
                        "w": w,
                        "h": h,
                        "fps_num": fps_num,
                        "fps_den": fps_den,
                        "frame_count": request.frame_count,
                        "source_path": info.get("path"),
                        "timecode": info.get("timecode"),
                        "color_tags": info.get("color"),
                        "sample_aspect_ratio": info.get("sample_aspect_ratio"),
                        "overwrite": request.overwrite,
                        "reserve_bytes": request.reserve_bytes,
                    },
                ).result(timeout=15.0)
                partial_path = Path(str(start_res.payload["partial_path"]))
                session.register_partial(partial_path)

                with ShmSenderChannel(session.session_id, "export") as chan:
                    for offset in range(request.frame_count):
                        ctx.check_cancelled()
                        raw = provider(request.start_frame + offset, w, h, fmt)
                        desc = chan.send_frame(raw, w=w, h=h, fmt=fmt, timeout_sec=5.0)
                        ack_res = self._win.supervisor.send_command(
                            "export",
                            "export.frame",
                            {"index": offset, "frame": desc.to_dict()},
                        ).result(timeout=15.0)
                        chan.ack(str(ack_res.payload["ack"]))

                        done = offset + 1
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        eta_s = (elapsed / done) * (request.frame_count - done)
                        ctx.report_progress(done, request.frame_count, eta_s=eta_s)
                        self._win._export_progress_sig.emit(
                            done, request.frame_count, f"ETA {eta_s:.1f}s"
                        )

                ctx.check_cancelled()
                fin = self._win.supervisor.send_command("export", "export.finish", {}).result(
                    timeout=30.0
                )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                emitted = True
                self._win._export_done_sig.emit(str(fin.payload["path"]))
            except CancelledError:
                with contextlib.suppress(Exception):
                    if self._win.supervisor.is_running("export"):
                        self._win.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                emitted = True
                self._win._export_cancelled_sig.emit()
                raise
            except VmtError as exc:
                with contextlib.suppress(Exception):
                    if self._win.supervisor.is_running("export"):
                        self._win.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                emitted = True
                self._win._export_failed_sig.emit("Export Failed", format_error_for_user(exc))
                raise
            except Exception as exc:
                with contextlib.suppress(Exception):
                    if self._win.supervisor.is_running("export"):
                        self._win.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                err = exception_to_vmt_error(exc)
                emitted = True
                self._win._export_failed_sig.emit("Export Failed", format_error_for_user(err))
                raise
            finally:
                if not emitted:
                    self._win._export_cancelled_sig.emit()

        job_id = self._win.jobs.submit(
            f"Export {request.dest.name}",
            _run_export,
            on_force_cancel=_force_cancel,
        )
        self._win._active_job_id = job_id
        return job_id

    def cancel_active_job(self) -> None:
        job_id = self._win._active_job_id
        if job_id is None:
            return
        self._win._cancelling_track = True
        self._win._cancelling_matte = True
        self._win.cancel_job_btn.setText("Cancelling...")
        self._win.cancel_job_btn.setEnabled(False)
        if self._win._active_track_run_id is not None:
            self._win.tools_panel.set_tracking_cancelling()
        if self._win._active_matte_run_id is not None:
            self._win.tools_panel.set_matting_cancelling()
        self._win.jobs_label.setText("JOBS: Cancelling...")
        threading.Thread(
            target=lambda: self._win.jobs.cancel(job_id, kill_timeout_sec=0.6),
            name="vmt-cancel",
            daemon=True,
        ).start()

    def _on_export_progress_ui(self, done: int, total: int, eta_text: str) -> None:
        self._win.export_progress_bar.setMaximum(max(1, total))
        self._win.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self._win.jobs_label.setText(f"JOBS: Exporting {pct}% · {eta_text}")

    def _reset_export_bar(self) -> None:
        self._win.export_progress_bar.setVisible(False)
        self._win.cancel_job_btn.setText("Cancel")
        self._win.cancel_job_btn.setEnabled(True)
        self._win.cancel_job_btn.setVisible(False)
        self._win.jobs_label.setText("JOBS: idle")
        self._win._active_job_id = None

    def _on_export_done_ui(self, final_path_str: str) -> None:
        self._win.last_export_path = Path(final_path_str)
        self._win._reset_export_bar()
        self._win.jobs_label.setText(f"JOBS: Exported {self._win.last_export_path.name}")

    def _on_export_cancelled_ui(self) -> None:
        self._win._reset_export_bar()
        self._win.jobs_label.setText("JOBS: Export cancelled")

    def _on_export_failed_ui(self, title: str, message: str) -> None:
        self._win._reset_export_bar()
        self._win._show_error(title, message)
