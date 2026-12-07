"""Application shell: single main window, dark theme, lifecycle, settings (M0-11, M1-07..11).

Layout follows docs/07 §1:
- Menu bar (File, Edit, View, Help) + GPU readiness indicator
- Left: Tools placeholder | Center: ViewerWidget | Right: InspectorPanel
- Bottom: TimelineWidget + Jobs & Disk status bar
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeySequence,
    QPalette,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from vmt.app.export_dialog import ExportDialog, ExportRequest
from vmt.app.inspector import InspectorPanel
from vmt.app.media_bridge import MediaBridge
from vmt.app.playback import PlaybackController
from vmt.app.timeline import TimelineWidget
from vmt.app.viewer import ViewerWidget
from vmt.core.config import AppConfig, load_config, save_config
from vmt.core.errors import CancelledError, VmtError, exception_to_vmt_error, format_error_for_user
from vmt.core.hardware import HardwareReport, probe_hardware
from vmt.core.identity import APP_TITLE
from vmt.core.jobs import JobContext, JobManager
from vmt.core.protocol import Message
from vmt.core.shm import PixelFormat, ShmSenderChannel
from vmt.core.supervisor import WorkerSupervisor
from vmt.core.workspace import SessionHandle, WorkspaceManager
from vmt.pipeline.presets import select_export_frame_rate

logger = logging.getLogger(__name__)


def apply_dark_palette(app: QApplication) -> None:
    """Apply a clean dark palette suitable for video masking review."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(30, 30, 34))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Base, QColor(22, 22, 26))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(38, 38, 44))
    palette.setColor(QPalette.ColorRole.Text, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Button, QColor(45, 45, 52))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(64, 132, 224))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)


def _make_placeholder_panel(title: str, subtitle: str) -> QFrame:
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.StyledPanel)
    layout = QVBoxLayout(frame)
    heading = QLabel(title)
    heading.setStyleSheet("font-weight: bold;")
    body = QLabel(subtitle)
    body.setAlignment(Qt.AlignmentFlag.AlignCenter)
    body.setWordWrap(True)
    layout.addWidget(heading)
    layout.addWidget(body, stretch=1)
    return frame


def _parse_fps(info: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = info.get(key)
        if isinstance(raw, str) and raw not in {"", "0/0", "N/A"}:
            try:
                val = float(Fraction(raw))
                if val > 0.0:
                    return val
            except (ValueError, ZeroDivisionError):
                pass
    return 24.0


class MainWindow(QMainWindow):
    """Primary single-window application shell (docs/07 §1)."""

    _export_progress_sig = Signal(int, int, str)
    _export_done_sig = Signal(str)
    _export_failed_sig = Signal(str, str)
    _export_cancelled_sig = Signal()

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        workspace: WorkspaceManager | None = None,
        supervisor: WorkerSupervisor | None = None,
        jobs: JobManager | None = None,
        hardware_report: HardwareReport | None = None,
        show_error_dialogs: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1280, 760)
        self.setAcceptDrops(True)

        self.workspace = workspace if workspace is not None else WorkspaceManager()
        # Sweep orphan sessions & stale .partial exports on startup (FR-S02)
        self.startup_sweep = self.workspace.sweep_orphans()

        self.config: AppConfig = config if config is not None else load_config()
        self.supervisor = (
            supervisor
            if supervisor is not None
            else WorkerSupervisor(on_event=self._on_supervisor_event)
        )
        self.jobs = jobs if jobs is not None else JobManager()
        self.hardware: HardwareReport = (
            hardware_report
            if hardware_report is not None
            else probe_hardware(self.workspace.data_root)
        )
        self._show_error_dialogs = show_error_dialogs
        self._active_session: SessionHandle | None = None
        self._cleaned_up = False
        self.current_source_info: dict[str, Any] | None = None
        self.last_error_message: str | None = None
        self.in_frame: int | None = None
        self.out_frame: int | None = None
        self.last_frame_latency_ms: float | None = None
        self.last_export_path: Path | None = None
        self._active_job_id: str | None = None

        self.media_bridge = MediaBridge(self.supervisor, parent=self)
        self.playback = PlaybackController(parent=self)

        self._build_menus()
        self._build_body()
        self._build_status_bar()
        self._wire_signals()
        self._wire_shortcuts()

    def _on_supervisor_event(self, role: str, msg: Message) -> None:
        self.media_bridge.handle_supervisor_event(role, msg)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        file_menu = mb.addMenu("&File")

        self.open_action = QAction("&Open Video...", self)
        self.open_action.setShortcut(QKeySequence("Ctrl+O"))
        self.open_action.triggered.connect(self._on_open_dialog)
        file_menu.addAction(self.open_action)

        self.close_clip_action = QAction("&Close Clip", self)
        self.close_clip_action.setShortcut(QKeySequence("Ctrl+W"))
        self.close_clip_action.setEnabled(False)
        self.close_clip_action.triggered.connect(self.close_video)
        file_menu.addAction(self.close_clip_action)

        self.export_action = QAction("&Export...", self)
        self.export_action.setShortcut(QKeySequence("Ctrl+E"))
        self.export_action.setEnabled(False)
        self.export_action.triggered.connect(self._on_export_dialog)
        file_menu.addAction(self.export_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        mb.addMenu("&Edit")

        view_menu = mb.addMenu("&View")
        self.zoom_fit_action = QAction("Zoom &Fit", self)
        self.zoom_fit_action.triggered.connect(lambda: self.viewer_panel.fit_to_view())
        view_menu.addAction(self.zoom_fit_action)

        self.zoom_100_action = QAction("Zoom &100%", self)
        self.zoom_100_action.triggered.connect(lambda: self.viewer_panel.zoom_100())
        view_menu.addAction(self.zoom_100_action)

        self.zoom_in_action = QAction("Zoom &In", self)
        self.zoom_in_action.setShortcut(QKeySequence("Ctrl+="))
        self.zoom_in_action.triggered.connect(lambda: self.viewer_panel.zoom_by(1.25))
        view_menu.addAction(self.zoom_in_action)

        self.zoom_out_action = QAction("Zoom &Out", self)
        self.zoom_out_action.setShortcut(QKeySequence("Ctrl+-"))
        self.zoom_out_action.triggered.connect(lambda: self.viewer_panel.zoom_by(0.8))
        view_menu.addAction(self.zoom_out_action)

        view_menu.addSeparator()
        self.display_mode_action = QAction("Cycle Display &Mode", self)
        self.display_mode_action.triggered.connect(lambda: self.viewer_panel.cycle_display_mode())
        view_menu.addAction(self.display_mode_action)

        mb.addMenu("&Help")

        # GPU readiness corner widget (docs/07 §1)
        gpu = self.hardware.selected_gpu
        if self.hardware.ai_ready and gpu is not None:
            gpu_text = f"GPU: ● ready ({gpu.name})"
        elif gpu is not None:
            gpu_text = f"GPU: ○ driver/VRAM warning ({gpu.name})"
        else:
            gpu_text = "GPU: ○ unavailable"
        self.gpu_label = QLabel(gpu_text)
        self.gpu_label.setContentsMargins(8, 0, 12, 0)
        mb.setCornerWidget(self.gpu_label, Qt.Corner.TopRightCorner)

    def _build_body(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.tools_panel = _make_placeholder_panel(
            "TOOLS", "Point (+/−) · Box · Brush · Eraser\nFeather · Size"
        )
        self.tools_panel.setMinimumWidth(140)
        self.viewer_panel = ViewerWidget(central)
        self.inspector_panel = InspectorPanel(central)

        splitter.addWidget(self.tools_panel)
        splitter.addWidget(self.viewer_panel)
        splitter.addWidget(self.inspector_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)
        splitter.setStretchFactor(2, 1)

        self.timeline_bar = TimelineWidget(central)

        root_layout.addWidget(splitter, stretch=1)
        root_layout.addWidget(self.timeline_bar)
        self.setCentralWidget(central)

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.jobs_label = QLabel("JOBS: idle")
        self.export_progress_bar = QProgressBar(self)
        self.export_progress_bar.setFixedWidth(180)
        self.export_progress_bar.setVisible(False)
        self.cancel_job_btn = QPushButton("Cancel", self)
        self.cancel_job_btn.setVisible(False)
        self.cancel_job_btn.clicked.connect(self.cancel_active_job)
        self.disk_label = QLabel(f"Disk: {self.hardware.data_root_free_gb:.1f} GB free")
        sb.addWidget(self.jobs_label, stretch=1)
        sb.addWidget(self.export_progress_bar)
        sb.addWidget(self.cancel_job_btn)
        sb.addPermanentWidget(self.disk_label)
        self.setStatusBar(sb)

    def _wire_signals(self) -> None:
        self.media_bridge.clip_opened.connect(self._on_clip_opened)
        self.media_bridge.clip_open_failed.connect(self._on_clip_open_failed)
        self.media_bridge.frame_ready.connect(self._on_frame_ready)
        self.media_bridge.worker_crashed.connect(self._on_worker_crashed)

        self.timeline_bar.frame_selected.connect(self._on_timeline_scrub)
        self.timeline_bar.play_toggled.connect(self.playback.toggle_play)
        self.timeline_bar.step_requested.connect(self.playback.step)
        self.timeline_bar.in_clicked.connect(self.set_in_point)
        self.timeline_bar.out_clicked.connect(self.set_out_point)
        self.timeline_bar.clear_range_clicked.connect(self.clear_in_out_range)

        self.playback.frame_requested.connect(self._on_playback_frame_requested)
        self.playback.playing_changed.connect(self.timeline_bar.set_playing)

        self._export_progress_sig.connect(self._on_export_progress_ui)
        self._export_done_sig.connect(self._on_export_done_ui)
        self._export_failed_sig.connect(self._on_export_failed_ui)
        self._export_cancelled_sig.connect(self._on_export_cancelled_ui)

    def _wire_shortcuts(self) -> None:
        bindings: list[tuple[str, Any]] = [
            ("Space", self.playback.toggle_play),
            ("Left", lambda: self.playback.step(-1)),
            ("Right", lambda: self.playback.step(1)),
            ("Shift+Left", lambda: self.playback.step(-10)),
            ("Shift+Right", lambda: self.playback.step(10)),
            ("Home", self.playback.go_home),
            ("End", self.playback.go_end),
            ("I", self.set_in_point),
            ("O", self.set_out_point),
            ("Z", self.viewer_panel.fit_to_view),
            ("1", self.viewer_panel.zoom_100),
            ("M", self.viewer_panel.cycle_display_mode),
        ]
        self._shortcuts: list[QShortcut] = []
        for seq, slot in bindings:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    def _on_open_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            "",
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mts *.m2ts);;All Files (*)",
        )
        if selected:
            self.open_video(Path(selected))

    def open_video(self, path: Path) -> None:
        """Open ``path`` in an ephemeral session via the non-blocking ``media`` worker."""
        self.close_video()
        self.last_error_message = None

        try:
            session = self.workspace.create_session(media_identity={"path": str(path)})
        except Exception as exc:
            msg = f"Failed to create workspace session: {exc}"
            self._show_error("Cannot Open Video", msg)
            return

        self._active_session = session
        self.jobs_label.setText(f"Opening {path.name}...")
        self.media_bridge.open_clip(
            path,
            session_id=session.session_id,
            session_dir=session.session_dir,
            proxy_max_h=self.config.proxy_max_h,
        )

    def _on_clip_opened(self, info: dict[str, Any]) -> None:
        self.current_source_info = info
        frame_count = int(info.get("frame_count", 0))
        fps = _parse_fps(info)

        self.in_frame = None
        self.out_frame = None
        self.playback.configure(frame_count, fps)
        self.timeline_bar.configure(frame_count, fps)
        self.inspector_panel.set_source_info(info)
        self.close_clip_action.setEnabled(True)
        self.export_action.setEnabled(True)
        self.jobs_label.setText("JOBS: idle")

        if frame_count > 0:
            self.media_bridge.request_frame(0)

    def _on_clip_open_failed(self, title: str, message: str) -> None:
        self._close_active_session()
        self.jobs_label.setText("JOBS: idle")
        self._show_error(title, message)

    def _on_worker_crashed(self, message: str) -> None:
        self.playback.pause()
        self.jobs_label.setText("JOBS: idle")
        self._show_error("Worker Stopped", message)

    def _show_error(self, title: str, message: str) -> None:
        self.last_error_message = message
        logger.warning("%s: %s", title, message)
        if self._show_error_dialogs:
            QMessageBox.warning(self, title, message)

    def _on_timeline_scrub(self, index: int) -> None:
        self.playback.pause()
        self.playback.set_current_frame(index, emit=False)
        self.media_bridge.request_frame(index)

    def _on_playback_frame_requested(self, index: int) -> None:
        self.timeline_bar.set_current_frame(index)
        self.media_bridge.request_frame(index)

    def _on_frame_ready(self, index: int, image: QImage, latency_ms: float) -> None:
        self.last_frame_latency_ms = latency_ms
        self.viewer_panel.set_frame(index, image)

    def set_in_point(self) -> None:
        if self.playback.frame_count <= 0:
            return
        self.in_frame = self.playback.current_frame
        if self.out_frame is not None and self.in_frame > self.out_frame:
            self.out_frame = self.in_frame
        self.playback.set_range(self.in_frame, self.out_frame)
        self.timeline_bar.set_range(self.in_frame, self.out_frame)

    def set_out_point(self) -> None:
        if self.playback.frame_count <= 0:
            return
        self.out_frame = self.playback.current_frame
        if self.in_frame is not None and self.out_frame < self.in_frame:
            self.in_frame = self.out_frame
        self.playback.set_range(self.in_frame, self.out_frame)
        self.timeline_bar.set_range(self.in_frame, self.out_frame)

    def clear_in_out_range(self) -> None:
        self.in_frame = None
        self.out_frame = None
        self.playback.clear_range()
        self.timeline_bar.set_range(None, None)

    def close_video(self) -> None:
        """Close the active clip and remove its ephemeral session (FR-S01)."""
        self.playback.reset()
        self.timeline_bar.reset()
        self.viewer_panel.clear()
        self.inspector_panel.clear()
        self.media_bridge.close_clip()
        self.current_source_info = None
        self.in_frame = None
        self.out_frame = None
        self.close_clip_action.setEnabled(False)
        self.export_action.setEnabled(False)
        self._close_active_session()

    def _on_export_dialog(self) -> None:
        if self.current_source_info is None:
            return
        dlg = ExportDialog(
            self.current_source_info,
            in_frame=self.in_frame,
            out_frame=self.out_frame,
            default_preset=self.config.matte_preset_default,
            parent=self,
        )
        if dlg.exec() == ExportDialog.DialogCode.Accepted and dlg.request is not None:
            self.start_export(dlg.request)

    def start_export(
        self,
        request: ExportRequest,
        *,
        frame_provider: Callable[[int, int, int, str], bytes] | None = None,
    ) -> str:
        """Queue an asynchronous export job on ``JobManager`` + ``ExportWorker`` (M2-11, FR-Y08)."""
        if self.current_source_info is None or self._active_session is None:
            raise RuntimeError("No open clip session for export")

        info = dict(self.current_source_info)
        session = self._active_session
        w = int(info["display_w"])
        h = int(info["display_h"])
        fps_num, fps_den = select_export_frame_rate(info)
        fmt: PixelFormat = (
            "gray8"
            if request.mode == "matte"
            else ("rgb24" if request.mode == "composite" else "rgba32")
        )

        def _default_provider(_idx: int, fw: int, fh: int, pfmt: str) -> bytes:
            bpp = 1 if pfmt == "gray8" else (3 if pfmt == "rgb24" else 4)
            return bytes([255]) * (fw * fh * bpp)

        provider = frame_provider if frame_provider is not None else _default_provider

        self.last_error_message = None
        self.last_export_path = None
        self.export_progress_bar.setRange(0, max(1, request.frame_count))
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.setVisible(True)
        self.cancel_job_btn.setVisible(True)
        self.jobs_label.setText(f"JOBS: Exporting {request.dest.name} (0%)")

        def _force_cancel() -> None:
            with contextlib.suppress(Exception):
                if self.supervisor.is_running("export"):
                    self.supervisor.send_command("export", "export.abort", {}).result(timeout=1.5)

        def _run_export(ctx: JobContext) -> None:
            partial_path: Path | None = None
            t0 = time.perf_counter()
            try:
                if not self.supervisor.is_running("export"):
                    self.supervisor.start_worker("export", handshake_timeout=10.0)
                start_res = self.supervisor.send_command(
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
                        ack_res = self.supervisor.send_command(
                            "export",
                            "export.frame",
                            {"index": offset, "frame": desc.to_dict()},
                        ).result(timeout=15.0)
                        chan.ack(str(ack_res.payload["ack"]))

                        done = offset + 1
                        elapsed = max(1e-6, time.perf_counter() - t0)
                        eta_s = (elapsed / done) * (request.frame_count - done)
                        ctx.report_progress(done, request.frame_count, eta_s=eta_s)
                        self._export_progress_sig.emit(
                            done, request.frame_count, f"ETA {eta_s:.1f}s"
                        )

                ctx.check_cancelled()
                fin = self.supervisor.send_command("export", "export.finish", {}).result(
                    timeout=30.0
                )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                self._export_done_sig.emit(str(fin.payload["path"]))
            except CancelledError:
                with contextlib.suppress(Exception):
                    if self.supervisor.is_running("export"):
                        self.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                self._export_cancelled_sig.emit()
                raise
            except VmtError as exc:
                with contextlib.suppress(Exception):
                    if self.supervisor.is_running("export"):
                        self.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                self._export_failed_sig.emit("Export Failed", format_error_for_user(exc))
                raise
            except Exception as exc:
                with contextlib.suppress(Exception):
                    if self.supervisor.is_running("export"):
                        self.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                err = exception_to_vmt_error(exc)
                self._export_failed_sig.emit("Export Failed", format_error_for_user(err))
                raise

        job_id = self.jobs.submit(
            f"Export {request.dest.name}",
            _run_export,
            on_force_cancel=_force_cancel,
        )
        self._active_job_id = job_id
        return job_id

    def cancel_active_job(self) -> None:
        if self._active_job_id is not None:
            self.jobs_label.setText("JOBS: Cancelling...")
            self.jobs.cancel(self._active_job_id, kill_timeout_sec=1.0)

    def _on_export_progress_ui(self, done: int, total: int, eta_text: str) -> None:
        self.export_progress_bar.setMaximum(max(1, total))
        self.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self.jobs_label.setText(f"JOBS: Exporting {pct}% · {eta_text}")

    def _reset_export_bar(self) -> None:
        self.export_progress_bar.setVisible(False)
        self.cancel_job_btn.setVisible(False)
        self.jobs_label.setText("JOBS: idle")
        self._active_job_id = None

    def _on_export_done_ui(self, final_path_str: str) -> None:
        self.last_export_path = Path(final_path_str)
        self._reset_export_bar()
        self.jobs_label.setText(f"JOBS: Exported {self.last_export_path.name}")

    def _on_export_cancelled_ui(self) -> None:
        self._reset_export_bar()
        self.jobs_label.setText("JOBS: Export cancelled")

    def _on_export_failed_ui(self, title: str, message: str) -> None:
        self._reset_export_bar()
        self._show_error(title, message)

    def _close_active_session(self) -> None:
        if self._active_session is not None:
            self._active_session.close(keep_session_for_resume=self.config.keep_session_for_resume)
            self._active_session = None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    self.open_video(Path(url.toLocalFile()))
                    event.acceptProposedAction()
                    return
        super().dropEvent(event)

    def update_config(self, new_config: AppConfig) -> None:
        """Replace in-memory config and persist immediately."""
        self.config = new_config
        save_config(self.config)

    def shutdown_services(self) -> None:
        """Persist settings, cancel jobs, stop workers, and close active session."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self.playback.reset()
        self.media_bridge.close_clip()
        try:
            save_config(self.config)
        except Exception:
            logger.exception("Failed to persist config on exit")
        self.jobs.shutdown()
        self.supervisor.shutdown_all()
        self._close_active_session()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shutdown_services()
        super().closeEvent(event)
