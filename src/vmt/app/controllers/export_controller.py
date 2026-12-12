"""Export dialog, streaming ExportWorker job, and status bar lifecycle (v0.2-A)."""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from vmt.app.export_dialog import ExportDialog, ExportRequest
from vmt.core.errors import (
    CancelledError,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
)
from vmt.core.ipc_schemas import ExportStartCmd
from vmt.core.jobs import JobContext
from vmt.core.shm import PixelFormat, ShmSenderChannel
from vmt.pipeline.compositing import (
    apply_alpha_mode_rgba,
    apply_edge_finishing_f32,
    apply_edge_finishing_u8,
    apply_edge_finishing_u16,
    estimate_foreground_rgb,
    estimate_foreground_rgb_f32,
    pack_gbrapf32le,
    srgb_to_linear_f32,
)
from vmt.pipeline.matting import CropBox, paste_alpha_to_full_frame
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
        has_mattes = False
        mask_store = self._win._mask_store
        if mask_store is not None:
            for fidx in mask_store.list_states():
                m = mask_store.get_mask(fidx)
                if m is not None and int(np.count_nonzero(m)) > 0:
                    has_mattes = True
                    break
        dlg = ExportDialog(
            self._win.current_source_info,
            in_frame=self._win.in_frame,
            out_frame=self._win.out_frame,
            default_preset=self._win.config.matte_preset_default,
            default_quality=self._win.config.quality_default,
            default_budget_mp=self._win.tools_panel.selected_matting_budget_mp(),
            parent=self._win,
            project_path=self._win._project_path,
            has_mattes=has_mattes,
            add_to_queue_handler=self._win._add_to_batch_queue,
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
        is_png16 = request.mode == "matte" and request.preset == "png16_sequence"
        is_exr_gray = request.mode == "matte" and request.preset == "exr_sequence"
        is_exr_rgba = request.mode == "matte" and request.preset == "exr_rgba_sequence"
        fmt: PixelFormat = (
            "grayf32"
            if is_exr_gray
            else "gbrapf32"
            if is_exr_rgba
            else "gray16"
            if is_png16
            else (
                "gray8"
                if request.mode == "matte"
                else ("rgb24" if request.mode == "composite" else "rgba32")
            )
        )
        edge_proxy = self._win.inspector_panel.edge_settings()
        proxy_h = self._win._mask_store.height if self._win._mask_store is not None else h
        edge_full = edge_proxy.scaled(h / max(1, proxy_h))
        do_defringe = bool(request.defringe_enabled)

        def _load_full_alpha_u8(idx: int, fw: int, fh: int) -> NDArray[np.uint8]:
            if self._win._mask_store is not None:
                if request.quality == "final":
                    crop_entry = self._win._mask_store.get_crop_alpha(idx)
                    if crop_entry is not None and (crop_entry.full_w, crop_entry.full_h) == (
                        fw,
                        fh,
                    ):
                        return paste_alpha_to_full_frame(
                            crop_entry.alpha_u8,
                            CropBox(*crop_entry.crop_box),
                            fw,
                            fh,
                        )
                    alpha = self._win._mask_store.get_alpha(idx)
                    if alpha is not None:
                        if alpha.shape != (fh, fw):
                            up = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_CUBIC)
                            return np.ascontiguousarray(up, dtype=np.uint8)
                        return alpha
                stored = self._win._mask_store.get_mask(idx)
                if stored is not None:
                    if stored.shape != (fh, fw):
                        up = cv2.resize(stored, (fw, fh), interpolation=cv2.INTER_LINEAR)
                        return np.ascontiguousarray(up, dtype=np.uint8)
                    return stored
            return np.full((fh, fw), 255, dtype=np.uint8)

        def _default_provider(idx: int, fw: int, fh: int, pfmt: str) -> bytes:
            alpha_u8 = _load_full_alpha_u8(idx, fw, fh)
            if pfmt == "grayf32":
                return (
                    apply_edge_finishing_f32(
                        alpha_u8,
                        feather_px=edge_full.feather_px,
                        choke_px=edge_full.choke_px,
                        gamma=edge_full.matte_gamma,
                    )
                    .astype("<f4")
                    .tobytes()
                )
            if pfmt == "gray16":
                return apply_edge_finishing_u16(
                    alpha_u8,
                    feather_px=edge_full.feather_px,
                    choke_px=edge_full.choke_px,
                    gamma=edge_full.matte_gamma,
                ).tobytes()
            if pfmt == "gray8":
                if not edge_full.is_alpha_identity:
                    alpha_u8 = apply_edge_finishing_u8(
                        alpha_u8,
                        feather_px=edge_full.feather_px,
                        choke_px=edge_full.choke_px,
                        gamma=edge_full.matte_gamma,
                    )
                return alpha_u8.tobytes()

            # composite (rgb24) or alpha_video (rgba32): fetch full-res RGB from MediaWorker
            alpha_f32 = apply_edge_finishing_f32(
                alpha_u8,
                feather_px=edge_full.feather_px,
                choke_px=edge_full.choke_px,
                gamma=edge_full.matte_gamma,
            )
            f_res = self._win.supervisor.send_command(
                "media", "media.full_frame", {"index": idx}
            ).result(timeout=30.0)
            from vmt.core.shm import FrameDescriptor, read_shm_frame

            f_desc = FrameDescriptor.from_dict(f_res.payload)
            f_raw = read_shm_frame(f_desc)
            self._win.supervisor.send_command("media", "shm.ack", {"shm": f_desc.shm})
            rgb_u8 = np.frombuffer(f_raw, dtype=np.uint8).reshape((f_desc.h, f_desc.w, 3)).copy()
            if pfmt == "gbrapf32":
                # Float EXR: decontaminate in float sRGB (crop-local), then EOTF
                # to linear and pack with ffmpeg-premultiply compensation.
                if do_defringe:
                    fg_srgb_f32 = rgb_u8.astype(np.float32) * (1.0 / 255.0)
                    ys, xs = np.nonzero(alpha_f32 > 0.004)
                    if ys.size > 0:
                        pad = 24
                        y0 = max(0, int(np.min(ys)) - pad)
                        y1 = min(fh, int(np.max(ys)) + pad + 1)
                        x0 = max(0, int(np.min(xs)) - pad)
                        x1 = min(fw, int(np.max(xs)) + pad + 1)
                        fg_srgb_f32[y0:y1, x0:x1] = estimate_foreground_rgb_f32(
                            rgb_u8[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1]
                        )
                    rgb_lin = srgb_to_linear_f32(fg_srgb_f32)
                else:
                    rgb_lin = srgb_to_linear_f32(rgb_u8)
                return pack_gbrapf32le(rgb_lin, alpha_f32, request.alpha_mode)
            if do_defringe:
                # Crop-local foreground color decontamination on un-multiplied RGB first
                ys, xs = np.nonzero(alpha_f32 > 0.004)
                if ys.size > 0:
                    pad = 24
                    y0 = max(0, int(np.min(ys)) - pad)
                    y1 = min(fh, int(np.max(ys)) + pad + 1)
                    x0 = max(0, int(np.min(xs)) - pad)
                    x1 = min(fw, int(np.max(xs)) + pad + 1)
                    rgb_u8[y0:y1, x0:x1] = estimate_foreground_rgb(
                        rgb_u8[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1]
                    )
            if pfmt == "rgba32":
                return apply_alpha_mode_rgba(
                    rgb_u8, alpha_f32, alpha_mode=request.alpha_mode
                ).tobytes()
            # composite (rgb24) over black
            comp = np.clip(
                np.round(rgb_u8.astype(np.float32) * alpha_f32[:, :, None]), 0.0, 255.0
            ).astype(np.uint8)
            return comp.tobytes()

        provider = frame_provider if frame_provider is not None else _default_provider

        self._win.last_error_message = None
        self._win.last_export_path = None
        self._win.reveal_export_btn.setVisible(False)
        self._win.job_state.begin_exporting(
            request.frame_count, f"JOBS: Exporting {request.dest.name} (0%)"
        )

        def _force_cancel() -> None:
            if self._win.supervisor.is_running("gpu"):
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
                needs_matte = False
                end_f = request.start_frame + request.frame_count - 1
                if (
                    request.quality == "final"
                    and frame_provider is None
                    and self._win._mask_store is not None
                    and self._win.hardware.ai_ready
                ):
                    needs_matte = any(
                        not self._win._mask_store.has_alpha(f)
                        and (m := self._win._mask_store.get_mask(f)) is not None
                        and int(np.count_nonzero(m)) > 0
                        for f in range(request.start_frame, end_f + 1)
                    )

                if not self._win.supervisor.is_running("export"):
                    self._win.supervisor.start_worker("export", handshake_timeout=10.0)
                start_res = self._win.supervisor.send_command(
                    "export",
                    "export.start",
                    ExportStartCmd(
                        mode=request.mode,
                        preset=request.preset,
                        dest=str(request.dest),
                        w=w,
                        h=h,
                        fps_num=fps_num,
                        fps_den=fps_den,
                        frame_count=request.frame_count,
                        source_path=str(info["path"]) if info.get("path") is not None else None,
                        timecode=str(info["timecode"])
                        if info.get("timecode") is not None
                        else None,
                        color_tags=dict(info["color"])
                        if isinstance(info.get("color"), dict)
                        else None,
                        sample_aspect_ratio=str(info["sample_aspect_ratio"])
                        if info.get("sample_aspect_ratio") is not None
                        else None,
                        overwrite=request.overwrite,
                        reserve_bytes=request.reserve_bytes,
                    ).to_dict(),
                ).result(timeout=15.0)
                partial_path = Path(str(start_res.payload["partial_path"]))
                session.register_partial(partial_path)

                if needs_matte and request.mode == "matte" and self._win._mask_store is not None:
                    # Overlapped GPU matting + CPU FFmpeg export (v0.2-B, D-07 single GPU worker)
                    self._win._status_msg_sig.emit("JOBS: Matting & exporting (Final Quality)...")
                    frame_q: queue.Queue[tuple[int, NDArray[np.uint8]] | None] = queue.Queue(
                        maxsize=8
                    )
                    consumer_err: list[BaseException] = []

                    def _export_consumer() -> None:
                        try:
                            with ShmSenderChannel(session.session_id, "export") as chan:
                                while True:
                                    if ctx.cancelled:
                                        return
                                    try:
                                        item = frame_q.get(timeout=0.05)
                                    except queue.Empty:
                                        continue
                                    if item is None:
                                        return
                                    offset, full_alpha = item
                                    if is_png16:
                                        payload_bytes = apply_edge_finishing_u16(
                                            full_alpha,
                                            feather_px=edge_full.feather_px,
                                            choke_px=edge_full.choke_px,
                                            gamma=edge_full.matte_gamma,
                                        ).tobytes()
                                    else:
                                        if not edge_full.is_alpha_identity:
                                            full_alpha = apply_edge_finishing_u8(
                                                full_alpha,
                                                feather_px=edge_full.feather_px,
                                                choke_px=edge_full.choke_px,
                                                gamma=edge_full.matte_gamma,
                                            )
                                        payload_bytes = full_alpha.tobytes()
                                    desc = chan.send_frame(
                                        payload_bytes, w=w, h=h, fmt=fmt, timeout_sec=5.0
                                    )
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
                        except BaseException as exc:
                            consumer_err.append(exc)

                    consumer_thread = threading.Thread(
                        target=_export_consumer, name="vmt-export-pipe", daemon=True
                    )
                    consumer_thread.start()

                    def _on_finalized(fidx: int, full_alpha: NDArray[np.uint8]) -> None:
                        offset = fidx - request.start_frame
                        while not ctx.cancelled and not consumer_err:
                            try:
                                frame_q.put((offset, full_alpha), timeout=0.05)
                                return
                            except queue.Full:
                                continue
                        if consumer_err:
                            raise consumer_err[0]
                        raise CancelledError("Export cancelled during matting")

                    try:
                        _cnt, cancelled_matte = self._win._run_matting_range_blocking(
                            ctx,
                            session,
                            self._win._mask_store,
                            request.start_frame,
                            end_f,
                            w,
                            h,
                            request.matting_budget_mp,
                            on_finalized_frame=_on_finalized,
                        )
                        if cancelled_matte or ctx.cancelled:
                            raise CancelledError("Export cancelled during matting")
                        while not ctx.cancelled and not consumer_err:
                            try:
                                frame_q.put(None, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                    finally:
                        if ctx.cancelled or consumer_err:
                            with contextlib.suppress(queue.Empty):
                                while True:
                                    frame_q.get_nowait()
                            with contextlib.suppress(queue.Full):
                                frame_q.put_nowait(None)
                        consumer_thread.join(timeout=30.0)
                    if consumer_err:
                        raise consumer_err[0]
                else:
                    if needs_matte and self._win._mask_store is not None:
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
        self._win.job_state.begin_cancelling()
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
        self._win._active_job_id = None
        self._win.job_state.finish("JOBS: idle")

    def _on_export_done_ui(self, final_path_str: str) -> None:
        self._win.last_export_path = Path(final_path_str)
        self._win._reset_export_bar()
        self._win.reveal_export_btn.setVisible(True)
        self._win.jobs_label.setText(f"JOBS: Exported {self._win.last_export_path.name}")

    def _on_export_cancelled_ui(self) -> None:
        self._win._reset_export_bar()
        self._win.jobs_label.setText("JOBS: Export cancelled")

    def _on_export_failed_ui(self, title: str, message: str) -> None:
        self._win._reset_export_bar()
        self._win._show_error(title, message)
