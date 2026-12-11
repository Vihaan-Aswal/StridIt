"""Application shell: single main window, dark theme, lifecycle, settings (M0-11, M1-07..11).

Layout follows docs/07 §1:
- Menu bar (File, Edit, View, Help) + GPU readiness indicator
- Left: Tools placeholder | Center: ViewerWidget | Right: InspectorPanel
- Bottom: TimelineWidget + Jobs & Disk status bar
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import shutil
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeoutError
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QIcon,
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
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from vmt.app.about_dialog import AboutDialog
from vmt.app.export_dialog import ExportDialog, ExportRequest
from vmt.app.inspector import InspectorPanel
from vmt.app.media_bridge import MediaBridge
from vmt.app.model_manager_dialog import ModelManagerDialog
from vmt.app.playback import PlaybackController
from vmt.app.settings_dialog import SettingsDialog
from vmt.app.shortcuts_dialog import ShortcutsDialog
from vmt.app.timeline import TimelineWidget
from vmt.app.tools_panel import ToolsPanel
from vmt.app.viewer import ToolMode, ViewerWidget
from vmt.core.config import AppConfig, load_config, save_config
from vmt.core.diagnostics import collect_diagnostics_text
from vmt.core.errors import (
    CancelledError,
    MessageKey,
    VmtError,
    exception_to_vmt_error,
    format_error_for_user,
    format_user_message,
)
from vmt.core.hardware import (
    MIN_NVIDIA_DRIVER_STR,
    MIN_RECOMMENDED_VRAM_MB,
    HardwareReport,
    PowerSource,
    probe_hardware,
)
from vmt.core.identity import APP_NAME, APP_TITLE
from vmt.core.jobs import JobContext, JobManager, ThermalSlowdownMonitor
from vmt.core.protocol import Message
from vmt.core.shm import FrameDescriptor, PixelFormat, ShmSenderChannel, read_shm_frame
from vmt.core.supervisor import WorkerSupervisor
from vmt.core.workspace import SessionHandle, WorkspaceManager
from vmt.pipeline.mask_edit import (
    BatchMaskEdit,
    DirtyRoi,
    EditTarget,
    MaskPatchEdit,
    MaskUndoStack,
    PromptEdit,
    apply_patch,
    make_mask_patch_edit,
)
from vmt.pipeline.mask_store import KeyFlag, MaskStore
from vmt.pipeline.matting import (
    DEFAULT_CHUNK_OVERLAP,
    blend_overlap_alpha,
    paste_alpha_to_full_frame,
    plan_matting_chunks,
    prepare_first_mask_crop,
    prepare_seed_alpha_crop,
)
from vmt.pipeline.presets import select_export_frame_rate
from vmt.pipeline.project import (
    PROJECT_EXT,
    ProjectLockedKey,
    ProjectMediaRef,
    ProjectPrompt,
    ProjectSettings,
    VmtProject,
    autosave_path,
    clear_autosave,
    decode_mask_b64,
    encode_mask_b64,
    find_autosave,
    load_project,
    relink_project_media,
    save_project,
)
from vmt.pipeline.proxy import compute_proxy_dimensions
from vmt.pipeline.segments import (
    SegmentPlan,
    compute_correction_span,
    find_mask_gaps,
    plan_segments,
)

logger = logging.getLogger(__name__)


def load_app_icon() -> QIcon | None:
    """Locate bundled ``vmt.ico`` for the Qt window/dialog icon (M6B-01)."""
    candidates: list[Path] = []
    meipass: object = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        candidates.append(Path(meipass) / "vmt.ico")
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend(
        [
            exe_dir / "_internal" / "vmt.ico",
            exe_dir / "vmt.ico",
            Path(r"D:\Video Masking Project Downloads\build\vmt.ico"),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            icon = QIcon(str(cand))
            if not icon.isNull():
                return icon
    return None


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


def _compute_ai_gate_reason(hw: HardwareReport) -> str | None:
    if hw.selected_gpu is None:
        return format_user_message(MessageKey.NO_SUPPORTED_GPU, gpu="none")
    if hw.selected_gpu.vram_total_mb < MIN_RECOMMENDED_VRAM_MB:
        return format_user_message(MessageKey.NO_SUPPORTED_GPU, gpu=hw.selected_gpu.name)
    if not hw.driver_meets_minimum:
        return format_user_message(MessageKey.DRIVER_TOO_OLD, min=MIN_NVIDIA_DRIVER_STR)
    return None


class MainWindow(QMainWindow):
    """Primary single-window application shell (docs/07 §1)."""

    _export_progress_sig = Signal(int, int, str)
    _export_done_sig = Signal(str)
    _export_failed_sig = Signal(str, str)
    _export_cancelled_sig = Signal()
    _prompt_mask_sig = Signal(int, object)
    _track_mask_sig = Signal(int, int, object, int)
    _track_progress_sig = Signal(int, int, int, str)
    _track_done_sig = Signal(int, int, bool)
    _track_failed_sig = Signal(int, str, str)
    _matte_frame_sig = Signal(int, int, object)
    _matte_progress_sig = Signal(int, int, int, str)
    _matte_done_sig = Signal(int, int, bool)
    _matte_failed_sig = Signal(int, str, str)
    _status_msg_sig = Signal(str)
    _prompt_failed_sig = Signal(str)
    _project_loaded_sig = Signal(object, str)
    _project_load_failed_sig = Signal(str, str)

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
        self.ai_disabled_reason: str | None = _compute_ai_gate_reason(self.hardware)
        self._mask_store: MaskStore | None = None
        self._frame_prompts: dict[
            int, tuple[list[tuple[float, float, int]], tuple[float, float, float, float] | None]
        ] = {}
        self._frame_seed_masks: dict[int, NDArray[np.uint8]] = {}
        self._strip_states: dict[int, str] = {}
        self._loaded_tracker_seg: tuple[int, int] | None = None
        self._last_track_preview_t: float = 0.0
        self._cached_media_ref: ProjectMediaRef | None = None
        self._track_done_event = threading.Event()
        self._track_error_msg: str | None = None
        self._tracker_load_lock = threading.Lock()
        self._tracker_loaded = False
        self._prompt_lock = threading.Lock()
        self._prompt_inflight = False
        self._pending_prompt_frame: int | None = None
        self._prompt_reset_frames: set[int] = set()
        self._error_dialog_open = False
        self._track_run_seq: int = 0
        self._active_track_run_id: int | None = None
        self._active_track_write_bounds: tuple[int, int] | None = None
        self._cancelling_track: bool = False
        self._matte_done_event = threading.Event()
        self._matte_error_msg: str | None = None
        self._matting_load_lock = threading.Lock()
        self._matting_loaded = False
        self._matting_loaded_budget_mp: float | None = None
        self._matte_run_seq: int = 0
        self._active_matte_run_id: int | None = None
        self._cancelling_matte: bool = False
        self._undo_stack = MaskUndoStack()
        self._pre_stroke_mask: NDArray[np.uint8] | None = None
        self._pre_stroke_target: EditTarget = "mask"
        self._pre_stroke_key_flag: str | None = None
        self._pre_stroke_strip_state: str | None = None
        self._pre_stroke_had_alpha: bool = False
        self._scene_cuts: list[int] = []
        self._project_path: Path | None = None
        self._project_dirty: bool = False
        self._pending_project: VmtProject | None = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(self.config.autosave_interval_s * 1000)
        self._autosave_timer.timeout.connect(self._on_autosave_timer)
        self._autosave_timer.start()

        self.media_bridge = MediaBridge(self.supervisor, parent=self)
        self.playback = PlaybackController(parent=self)

        self._thermal_monitor = ThermalSlowdownMonitor()
        self._build_menus()
        self._build_body()
        self._build_status_bar()
        self._wire_signals()
        self._wire_shortcuts()
        self.tools_panel.set_ai_enabled(self.hardware.ai_ready, self.ai_disabled_reason)
        self.update_power_status(self.hardware.power_source)
        if self._show_error_dialogs:
            QTimer.singleShot(250, self._check_models_on_startup)

    def _on_supervisor_event(self, role: str, msg: Message) -> None:
        self.media_bridge.handle_supervisor_event(role, msg)
        if role == "matting":
            if msg.name == "progress":
                run_id = self._active_matte_run_id
                if run_id is None or self._cancelling_matte:
                    return
                done = int(msg.payload.get("done", 0))
                total = int(msg.payload.get("total", 1))
                eta_s = float(msg.payload.get("eta_s", 0.0))
                stage_ms = msg.payload.get("stage_ms")
                gpu_ms = float(stage_ms.get("gpu", 0.0)) if isinstance(stage_ms, dict) else 0.0
                eta_text = f"ETA {eta_s:.1f}s"
                if gpu_ms > 0.0:
                    spf, slowdown = self._thermal_monitor.record_frame(gpu_ms / 1000.0)
                    eta_text = f"{spf:.2f} s/f · {eta_text}"
                    if slowdown:
                        eta_text += " · ⚠ Thermal slowdown"
                self._matte_progress_sig.emit(run_id, done, total, eta_text)
            elif msg.name == "matte.done":
                self._matte_error_msg = None
                self._matte_done_event.set()
            elif msg.name == "matte.error":
                self._matte_error_msg = str(msg.payload.get("detail", "Matting failed."))
                self._matte_done_event.set()
            elif msg.name == "worker.crashed":
                self._matting_loaded = False
                self._matting_loaded_budget_mp = None
                self._matte_error_msg = "Matting worker stopped unexpectedly."
                self._matte_done_event.set()
            return
        if role != "tracker":
            return
        if msg.name == "track.mask":
            desc = FrameDescriptor.from_dict(msg.payload["mask"])
            raw = read_shm_frame(desc)
            with contextlib.suppress(Exception):
                self.supervisor.send_command("tracker", "shm.ack", {"shm": desc.shm})
            run_id = self._active_track_run_id
            if run_id is None or self._cancelling_track:
                return
            fidx = int(msg.payload["frame"])
            bounds = self._active_track_write_bounds
            if bounds is not None and not (bounds[0] <= fidx <= bounds[1]):
                return
            mask_u8 = np.frombuffer(raw, dtype=np.uint8).reshape((desc.h, desc.w)).copy()
            area_px = int(msg.payload.get("area_px", 0))
            if self._mask_store is not None and self._mask_store.put_mask(
                fidx, mask_u8, key_flag="ai"
            ):
                self._mask_store.delete_alpha(fidx)
            self._track_mask_sig.emit(run_id, fidx, mask_u8, area_px)
        elif msg.name == "progress":
            run_id = self._active_track_run_id
            if run_id is None or self._cancelling_track:
                return
            done = int(msg.payload.get("done", 0))
            total = int(msg.payload.get("total", 1))
            eta_s = float(msg.payload.get("eta_s", 0.0))
            self._track_progress_sig.emit(run_id, done, total, f"ETA {eta_s:.1f}s")
        elif msg.name == "track.done":
            self._track_error_msg = None
            self._track_done_event.set()
        elif msg.name == "track.error":
            self._track_error_msg = str(msg.payload.get("detail", "Tracking failed."))
            self._track_done_event.set()
        elif msg.name == "worker.crashed":
            self._tracker_loaded = False
            self._loaded_tracker_seg = None
            self._track_error_msg = "Tracker worker stopped unexpectedly."
            self._track_done_event.set()

    def _build_menus(self) -> None:
        mb = self.menuBar()
        file_menu = mb.addMenu("&File")

        self.open_action = QAction("&Open Video...", self)
        self.open_action.setShortcut(QKeySequence("Ctrl+O"))
        self.open_action.triggered.connect(self._on_open_dialog)
        file_menu.addAction(self.open_action)

        self.open_project_action = QAction("Open &Project...", self)
        self.open_project_action.triggered.connect(self._on_open_project_dialog)
        file_menu.addAction(self.open_project_action)

        self.save_project_action = QAction("&Save Project", self)
        self.save_project_action.setShortcut(QKeySequence("Ctrl+S"))
        self.save_project_action.setEnabled(False)
        self.save_project_action.triggered.connect(self._on_save_project)
        file_menu.addAction(self.save_project_action)

        self.save_project_as_action = QAction("Save Project &As...", self)
        self.save_project_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.save_project_as_action.setEnabled(False)
        self.save_project_as_action.triggered.connect(self._on_save_project_as)
        file_menu.addAction(self.save_project_as_action)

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
        self.settings_action = QAction("&Settings...", self)
        self.settings_action.setShortcut(QKeySequence("Ctrl+,"))
        self.settings_action.triggered.connect(self.show_settings_dialog)
        file_menu.addAction(self.settings_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        edit_menu = mb.addMenu("&Edit")
        self.undo_action = QAction("&Undo", self)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_action.triggered.connect(self.undo_edit)
        edit_menu.addAction(self.undo_action)

        self.redo_action = QAction("&Redo", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(self.redo_edit)
        edit_menu.addAction(self.redo_action)

        self.mask_menu = mb.addMenu("&Mask")
        self.clear_mask_action = QAction("&Clear Frame Mask", self)
        self.clear_mask_action.triggered.connect(lambda: self.clear_frame_mask())
        self.mask_menu.addAction(self.clear_mask_action)

        self.copy_prev_mask_action = QAction("Copy Mask from &Previous Frame", self)
        self.copy_prev_mask_action.triggered.connect(lambda: self.copy_mask_from_neighbor(-1))
        self.mask_menu.addAction(self.copy_prev_mask_action)

        self.mask_menu.addSeparator()
        self.clear_range_masks_action = QAction("Clear Masks in &Range", self)
        self.clear_range_masks_action.triggered.connect(
            lambda: self.clear_masks_in_range(confirm_full=True)
        )
        self.mask_menu.addAction(self.clear_range_masks_action)

        self.fill_gaps_action = QAction("&Fill Mask Gaps in Range", self)
        self.fill_gaps_action.triggered.connect(self.fill_mask_gaps_in_range)
        self.mask_menu.addAction(self.fill_gaps_action)

        self.mask_menu.addSeparator()
        self.preview_matte_action = QAction("Preview Matte (&24f)", self)
        self.preview_matte_action.triggered.connect(lambda: self.preview_matte_24f())
        self.mask_menu.addAction(self.preview_matte_action)

        view_menu = mb.addMenu("&View")
        self.zoom_fit_action = QAction("Zoom &Fit", self)
        self.zoom_fit_action.setShortcut(QKeySequence("Ctrl+0"))
        self.zoom_fit_action.triggered.connect(lambda: self.viewer_panel.fit_to_view())
        view_menu.addAction(self.zoom_fit_action)

        self.zoom_100_action = QAction("Zoom &100%", self)
        self.zoom_100_action.triggered.connect(lambda: self.viewer_panel.zoom_100())
        view_menu.addAction(self.zoom_100_action)

        self.zoom_in_action = QAction("Zoom &In", self)
        self.zoom_in_action.setShortcuts([QKeySequence("Ctrl+="), QKeySequence("Ctrl++")])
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

        help_menu = mb.addMenu("&Help")
        self.shortcuts_action = QAction("&Keyboard Shortcuts...", self)
        self.shortcuts_action.triggered.connect(self.show_shortcuts_dialog)
        help_menu.addAction(self.shortcuts_action)

        self.model_manager_action = QAction("&Model Weights...", self)
        self.model_manager_action.triggered.connect(self.show_model_manager_dialog)
        help_menu.addAction(self.model_manager_action)

        self.copy_diagnostics_action = QAction("&Copy Diagnostics", self)
        self.copy_diagnostics_action.triggered.connect(self.copy_diagnostics_to_clipboard)
        help_menu.addAction(self.copy_diagnostics_action)

        help_menu.addSeparator()
        self.about_action = QAction(f"&About {APP_NAME} && Licenses...", self)
        self.about_action.triggered.connect(self.show_about_dialog)
        help_menu.addAction(self.about_action)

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
        self.tools_panel = ToolsPanel(central)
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
        self.power_label = QLabel("", self)
        self.power_label.setStyleSheet(
            "background-color: #3a2e18; color: #f6d38b; "
            "border: 1px solid #8a6a2b; border-radius: 3px; padding: 1px 6px;"
        )
        self.power_label.setVisible(False)
        self.disk_label = QLabel(f"Disk: {self.hardware.data_root_free_gb:.1f} GB free")
        sb.addWidget(self.jobs_label, stretch=1)
        sb.addWidget(self.export_progress_bar)
        sb.addWidget(self.cancel_job_btn)
        sb.addPermanentWidget(self.power_label)
        sb.addPermanentWidget(self.disk_label)
        self.setStatusBar(sb)

    def update_power_status(self, power_source: PowerSource | None = None) -> None:
        """Show or hide the battery-power warning in the status bar (M5-10, R-12)."""
        source = power_source if power_source is not None else self.hardware.power_source
        if source == "battery":
            self.power_label.setText("⚠ On battery — connect AC for full GPU speed")
            self.power_label.setVisible(True)
        else:
            self.power_label.setText("")
            self.power_label.setVisible(False)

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
        self.timeline_bar.mask_context_menu_requested.connect(self._on_timeline_context_menu)

        self.playback.frame_requested.connect(self._on_playback_frame_requested)
        self.playback.playing_changed.connect(self.timeline_bar.set_playing)

        self._export_progress_sig.connect(self._on_export_progress_ui)
        self._export_done_sig.connect(self._on_export_done_ui)
        self._export_failed_sig.connect(self._on_export_failed_ui)
        self._export_cancelled_sig.connect(self._on_export_cancelled_ui)

        self.tools_panel.tool_selected.connect(self._on_tool_selected)
        self.tools_panel.brush_size_changed.connect(self.viewer_panel.set_brush_size)
        self.tools_panel.brush_hardness_changed.connect(self.viewer_panel.set_brush_hardness)
        self.tools_panel.undo_prompt_clicked.connect(self.undo_prompt)
        self.tools_panel.clear_prompts_clicked.connect(self.clear_frame_prompts)
        self.tools_panel.track_backward_clicked.connect(lambda: self.start_tracking("backward"))
        self.tools_panel.track_clicked.connect(lambda: self.start_tracking("smart"))
        self.tools_panel.track_forward_clicked.connect(lambda: self.start_tracking("forward"))
        self.tools_panel.cancel_track_clicked.connect(self.cancel_active_job)
        self.tools_panel.refine_matte_clicked.connect(lambda: self.start_matting())
        self.tools_panel.preview_matte_clicked.connect(lambda: self.preview_matte_24f())
        self.tools_panel.cancel_matte_clicked.connect(self.cancel_active_job)
        self.tools_panel.matting_quality_changed.connect(self._on_matting_quality_changed)

        self.viewer_panel.point_prompted.connect(self._on_point_prompted)
        self.viewer_panel.prompt_stroke_finished.connect(self._on_prompt_stroke_finished)
        self.viewer_panel.box_prompted.connect(self._on_box_prompted)
        self.viewer_panel.brush_stroke_started.connect(self._on_brush_stroke_started)
        self.viewer_panel.brush_stroke_finished.connect(self._on_brush_stroke_finished)

        self._prompt_mask_sig.connect(self._on_prompt_mask_ui)
        self._track_mask_sig.connect(self._on_track_mask_ui)
        self._track_progress_sig.connect(self._on_track_progress_ui)
        self._track_done_sig.connect(self._on_track_done_ui)
        self._track_failed_sig.connect(self._on_track_failed_ui)
        self._matte_frame_sig.connect(self._on_matte_frame_ui)
        self._matte_progress_sig.connect(self._on_matte_progress_ui)
        self._matte_done_sig.connect(self._on_matte_done_ui)
        self._matte_failed_sig.connect(self._on_matte_failed_ui)
        self._status_msg_sig.connect(self._on_status_msg_ui)
        self._prompt_failed_sig.connect(self._on_prompt_failed_ui)
        self._project_loaded_sig.connect(self._on_project_loaded_ui)
        self._project_load_failed_sig.connect(self._on_project_load_failed_ui)

    def _wire_shortcuts(self) -> None:
        bindings: list[tuple[str, Any]] = [
            ("Space", self.playback.toggle_play),
            ("K", self.playback.toggle_play),
            ("Left", lambda: self.playback.step(-1)),
            ("Right", lambda: self.playback.step(1)),
            ("J", lambda: self.playback.step(-1)),
            ("L", lambda: self.playback.step(1)),
            (",", lambda: self.playback.step(-1)),
            (".", lambda: self.playback.step(1)),
            ("Shift+Left", lambda: self.playback.step(-10)),
            ("Shift+Right", lambda: self.playback.step(10)),
            ("Home", self.playback.go_home),
            ("End", self.playback.go_end),
            ("I", self.set_in_point),
            ("O", self.set_out_point),
            ("Z", self.viewer_panel.fit_to_view),
            ("1", self.viewer_panel.zoom_100),
            ("M", self.viewer_panel.cycle_display_mode),
            ("B", lambda: self._on_tool_selected("brush")),
            ("E", lambda: self._on_tool_selected("eraser")),
            ("[", lambda: self.tools_panel.set_brush_size(self.tools_panel.brush_size() - 4)),
            ("]", lambda: self.tools_panel.set_brush_size(self.tools_panel.brush_size() + 4)),
            (
                "Shift+[",
                lambda: self.tools_panel.set_brush_hardness(self.tools_panel.brush_hardness() - 10),
            ),
            (
                "Shift+]",
                lambda: self.tools_panel.set_brush_hardness(self.tools_panel.brush_hardness() + 10),
            ),
            ("T", lambda: self.start_tracking("smart")),
            ("Shift+T", lambda: self.start_tracking("backward")),
            ("?", self.show_shortcuts_dialog),
            ("F1", self.show_shortcuts_dialog),
            ("Escape", self.cancel_active_job),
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
            p = Path(selected)
            if p.name.endswith(PROJECT_EXT):
                self.load_project_file_async(p)
            else:
                self.open_video(p)

    def _on_open_project_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            f"Open {APP_NAME} Project",
            "",
            f"{APP_NAME} Project (*{PROJECT_EXT});;All Files (*)",
        )
        if selected:
            self.load_project_file_async(Path(selected))

    def _on_timeline_context_menu(self, global_pos_obj: object) -> None:
        if self.current_source_info is None:
            return
        pos: QPoint = global_pos_obj  # type: ignore[assignment]
        menu = QMenu(self)
        menu.addAction(self.clear_mask_action)
        menu.addAction(self.copy_prev_mask_action)
        menu.addSeparator()
        menu.addAction(self.clear_range_masks_action)
        menu.addAction(self.fill_gaps_action)
        menu.exec(pos)

    def _on_save_project(self) -> None:
        if self.current_source_info is None:
            return
        if self._project_path is not None:
            self.save_project_file(self._project_path)
        else:
            self._on_save_project_as()

    def _on_save_project_as(self) -> None:
        if self.current_source_info is None:
            return
        src = Path(str(self.current_source_info.get("path", "project")))
        default_p = str(src.with_suffix(PROJECT_EXT))
        selected, _ = QFileDialog.getSaveFileName(
            self,
            f"Save {APP_NAME} Project",
            default_p,
            f"{APP_NAME} Project (*{PROJECT_EXT})",
        )
        if selected:
            p = Path(selected)
            if not p.name.endswith(PROJECT_EXT):
                p = p.with_name(p.name + PROJECT_EXT)
            self.save_project_file(p)

    def show_shortcuts_dialog(self) -> None:
        """Open the keyboard shortcuts cheat sheet (M4-07)."""
        dlg = ShortcutsDialog(self)
        dlg.exec()

    def show_about_dialog(self) -> None:
        """Open the About and third-party licenses dialog (M6A-03, FR-Y03)."""
        dlg = AboutDialog(self)
        dlg.exec()

    def show_settings_dialog(self) -> None:
        """Open the Settings dialog and persist any changes (M6A-01)."""

        def _clean_now() -> str:
            report = self.workspace.sweep_orphans()
            return (
                f"Removed {len(report.removed_sessions)} orphan session(s), "
                f"{len(report.removed_partials)} partial file(s)."
            )

        dlg = SettingsDialog(
            config=self.config,
            hardware=self.hardware,
            data_root=self.workspace.data_root,
            on_clean_sessions=_clean_now,
            parent=self,
        )
        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            new_cfg = dlg.result_config()
            save_config(new_cfg)
            self.config = new_cfg
            self._autosave_timer.setInterval(self.config.autosave_interval_s * 1000)
            self.statusBar().showMessage("Settings saved.", 4000)

    def show_model_manager_dialog(self, *, verify_on_open: bool = True) -> None:
        """Open the offline Model Weights dialog (M6A-02, FR-Y01)."""
        from dataclasses import replace

        def _on_dir_changed(new_dir: str) -> None:
            updated = replace(self.config, models_dir=new_dir)
            save_config(updated)
            self.config = updated

        dlg = ModelManagerDialog(
            config=self.config,
            on_models_dir_changed=_on_dir_changed,
            verify_on_open=verify_on_open,
            parent=self,
        )
        dlg.exec()

    def _check_models_on_startup(self) -> None:
        """Offer the Model Weights dialog on startup if any weight file is missing."""
        from vmt.core.models import inspect_all_models

        statuses = inspect_all_models(verify_hash=False)
        if any(s.state != "verified" for s in statuses):
            self.show_model_manager_dialog(verify_on_open=False)

    def copy_diagnostics_to_clipboard(self) -> str:
        """Copy sanitized diagnostics text to the system clipboard (M6A-04, T-U08)."""
        text = collect_diagnostics_text(config=self.config, hardware=self.hardware)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self.statusBar().showMessage("Diagnostics copied to clipboard.", 4000)
        return text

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
        self.save_project_action.setEnabled(True)
        self.save_project_as_action.setEnabled(True)
        self.jobs_label.setText("JOBS: idle")

        self._frame_prompts.clear()
        self._frame_seed_masks.clear()
        self._strip_states.clear()
        self._scene_cuts.clear()
        self._undo_stack.clear()
        self._loaded_tracker_seg = None
        self._cached_media_ref = None
        if self._active_session is not None and frame_count > 0:
            dw = int(info.get("display_w", 1280))
            dh = int(info.get("display_h", 720))
            pw, ph = compute_proxy_dimensions(dw, dh, max_h=self.config.proxy_max_h)
            self._mask_store = MaskStore(self._active_session.session_dir, width=pw, height=ph)
        else:
            self._mask_store = None
        self.tools_panel.set_clip_loaded(frame_count > 0)
        self.tools_panel.set_matting_budget_mp(self.config.matting_budget_mp)
        self._on_tool_selected("point")

        if self._pending_project is not None:
            proj = self._pending_project
            self._pending_project = None
            self._apply_project_data(proj)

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
        if self._show_error_dialogs and not self._error_dialog_open:
            self._error_dialog_open = True
            try:
                QMessageBox.warning(self, title, message)
            finally:
                self._error_dialog_open = False

    def _on_status_msg_ui(self, text: str) -> None:
        self.jobs_label.setText(text)

    def _on_prompt_failed_ui(self, message: str) -> None:
        self.last_error_message = message
        logger.warning("Prompt Failed: %s", message)
        self.jobs_label.setText(f"JOBS: Prompt error — {message}")

    def _on_timeline_scrub(self, index: int) -> None:
        self.playback.pause()
        self.playback.set_current_frame(index, emit=False)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_prompts(pts, box, frame_index=index)
        self.media_bridge.request_frame(index)

    def _on_playback_frame_requested(self, index: int) -> None:
        self.timeline_bar.set_current_frame(index)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_prompts(pts, box, frame_index=index)
        self.media_bridge.request_frame(index)

    def _on_frame_ready(self, index: int, image: QImage, latency_ms: float) -> None:
        self.last_frame_latency_ms = latency_ms
        mask_u8: NDArray[np.uint8] | None = None
        if self._mask_store is not None:
            mask_u8 = self._mask_store.get_alpha(index)
            if mask_u8 is None:
                mask_u8 = self._mask_store.get_mask(index)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_frame(index, image, mask_u8=mask_u8)
        self.viewer_panel.set_prompts(pts, box, frame_index=index)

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
        if self.supervisor.is_running("tracker"):
            with contextlib.suppress(Exception):
                self.supervisor.send_command("tracker", "track.close_segment", {})
        self.current_source_info = None
        self._mask_store = None
        self._frame_prompts.clear()
        self._frame_seed_masks.clear()
        self._strip_states.clear()
        self._scene_cuts.clear()
        self._undo_stack.clear()
        self._loaded_tracker_seg = None
        self._active_track_write_bounds = None
        self._cached_media_ref = None
        self._project_path = None
        self._project_dirty = False
        clear_autosave(self.workspace.data_root)
        with self._prompt_lock:
            self._pending_prompt_frame = None
        self.in_frame = None
        self.out_frame = None
        self.close_clip_action.setEnabled(False)
        self.export_action.setEnabled(False)
        self.save_project_action.setEnabled(False)
        self.save_project_as_action.setEnabled(False)
        self.tools_panel.set_clip_loaded(False)
        self.tools_panel.set_tracking_active(False)
        self.tools_panel.set_matting_active(False)
        self._close_active_session()

    def _on_tool_selected(self, mode_str: str) -> None:
        mode: ToolMode = mode_str  # type: ignore[assignment]
        self.viewer_panel.set_tool_mode(mode)
        self.tools_panel.set_tool_mode(mode)

    def _on_point_prompted(self, px: float, py: float, label: int) -> None:
        if not self.hardware.ai_ready:
            self._show_error("AI Unavailable", self.ai_disabled_reason or "GPU unavailable.")
            return
        if self.current_source_info is None or self._mask_store is None:
            return
        idx = self.playback.current_frame
        pts, box = self._frame_prompts.get(idx, ([], None))
        if not pts and box is None and idx not in self._frame_seed_masks:
            existing = self._mask_store.get_mask(idx)
            if existing is not None and int(np.count_nonzero(existing)) > 0:
                self._frame_seed_masks[idx] = existing.copy()
        new_pts = [*pts, (px, py, label)]
        self._undo_stack.push(
            PromptEdit(
                frame_idx=idx,
                before_points=tuple(pts),
                before_box=box,
                after_points=tuple(new_pts),
                after_box=box,
            )
        )
        self._frame_prompts[idx] = (new_pts, box)
        self.viewer_panel.set_prompts(new_pts, box, frame_index=idx)
        self._run_prompt_async(idx)

    def _on_prompt_stroke_finished(self, sampled_obj: object, label: int) -> None:
        if not self.hardware.ai_ready:
            self._show_error("AI Unavailable", self.ai_disabled_reason or "GPU unavailable.")
            return
        if self.current_source_info is None or self._mask_store is None:
            return
        sampled: list[tuple[float, float]] = sampled_obj  # type: ignore[assignment]
        if not sampled:
            return
        idx = self.playback.current_frame
        pts, box = self._frame_prompts.get(idx, ([], None))
        if not pts and box is None and idx not in self._frame_seed_masks:
            existing = self._mask_store.get_mask(idx)
            if existing is not None and int(np.count_nonzero(existing)) > 0:
                self._frame_seed_masks[idx] = existing.copy()
        new_pts = [*pts, *[(x, y, label) for x, y in sampled]]
        self._undo_stack.push(
            PromptEdit(
                frame_idx=idx,
                before_points=tuple(pts),
                before_box=box,
                after_points=tuple(new_pts),
                after_box=box,
            )
        )
        self._frame_prompts[idx] = (new_pts, box)
        self.viewer_panel.set_prompts(new_pts, box, frame_index=idx)
        self._run_prompt_async(idx)

    def _on_box_prompted(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if not self.hardware.ai_ready:
            self._show_error("AI Unavailable", self.ai_disabled_reason or "GPU unavailable.")
            return
        if self.current_source_info is None or self._mask_store is None:
            return
        idx = self.playback.current_frame
        pts, box = self._frame_prompts.get(idx, ([], None))
        new_box = (x0, y0, x1, y1)
        self._undo_stack.push(
            PromptEdit(
                frame_idx=idx,
                before_points=tuple(pts),
                before_box=box,
                after_points=tuple(pts),
                after_box=new_box,
            )
        )
        self._frame_prompts[idx] = (pts, new_box)
        self.viewer_panel.set_prompts(pts, new_box, frame_index=idx)
        self._run_prompt_async(idx)

    def _on_brush_stroke_started(self) -> None:
        if self._mask_store is None:
            return
        idx = self.playback.current_frame
        alpha = self._mask_store.get_alpha(idx)
        if alpha is not None:
            self._pre_stroke_mask = alpha.copy()
            self._pre_stroke_target = "alpha"
            self._pre_stroke_had_alpha = True
        else:
            existing = self._mask_store.get_mask(idx)
            self._pre_stroke_mask = (
                existing.copy()
                if existing is not None
                else np.zeros((self._mask_store.height, self._mask_store.width), dtype=np.uint8)
            )
            self._pre_stroke_target = "mask"
            self._pre_stroke_had_alpha = False
        self._pre_stroke_key_flag = self._mask_store.get_key_flag(idx)
        self._pre_stroke_strip_state = self._strip_states.get(idx)
        self.viewer_panel.set_mask(self._pre_stroke_mask.copy())

    def _on_brush_stroke_finished(self, edited_obj: object, roi_obj: object) -> None:
        if self._mask_store is None or self._pre_stroke_mask is None:
            return
        idx = self.playback.current_frame
        edited_u8: NDArray[np.uint8] = edited_obj  # type: ignore[assignment]
        roi: DirtyRoi = roi_obj  # type: ignore[assignment]
        before_u8 = self._pre_stroke_mask
        if edited_u8.shape != before_u8.shape:
            edited_u8 = np.ascontiguousarray(
                cv2.resize(
                    edited_u8,
                    (before_u8.shape[1], before_u8.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                ),
                dtype=np.uint8,
            )
        patch = make_mask_patch_edit(
            idx,
            self._pre_stroke_target,
            before_u8,
            edited_u8,
            roi,
            prev_key_flag=self._pre_stroke_key_flag,
            prev_strip_state=self._pre_stroke_strip_state,
            had_alpha_before=self._pre_stroke_had_alpha,
        )
        self._undo_stack.push(patch)
        self._pre_stroke_mask = None

        if self._pre_stroke_target == "alpha":
            self._mask_store.put_alpha(idx, edited_u8)
            bin_u8 = np.ascontiguousarray((edited_u8 > 127).astype(np.uint8) * np.uint8(255))
            self._mask_store.put_mask(idx, bin_u8, key_flag="locked", force=True)
        else:
            self._mask_store.put_mask(idx, edited_u8, key_flag="locked", force=True)
            self._mask_store.delete_alpha(idx)

        self._strip_states[idx] = "locked"
        self.timeline_bar.strip.set_frame_states(self._strip_states)

    def _apply_prompt_state(
        self,
        idx: int,
        pts: list[tuple[float, float, int]],
        box: tuple[float, float, float, float] | None,
    ) -> None:
        if pts or box is not None:
            self._frame_prompts[idx] = (pts, box)
            self._prompt_reset_frames.add(idx)
            self.viewer_panel.set_prompts(pts, box, frame_index=idx)
            if self.hardware.ai_ready:
                self._run_prompt_async(idx)
        else:
            self._frame_prompts.pop(idx, None)
            self._prompt_reset_frames.add(idx)
            self.viewer_panel.set_prompts([], None, frame_index=idx)
            seed = self._frame_seed_masks.pop(idx, None)
            if seed is not None and self._mask_store is not None:
                self._mask_store.put_mask(idx, seed, key_flag="ai", force=True)
                self._strip_states[idx] = "ai"
                self.viewer_panel.set_mask(seed)
            else:
                self.viewer_panel.set_mask(None)
                if self._mask_store is not None:
                    self._mask_store.delete_mask(idx)
                self._strip_states.pop(idx, None)
            self.timeline_bar.strip.set_frame_states(self._strip_states)

    def _apply_patch_record(
        self,
        rec: MaskPatchEdit,
        *,
        reverse: bool,
    ) -> tuple[bool, NDArray[np.uint8] | None]:
        """Apply a single patch edit; returns ``(applied, viewer_mask_or_None)``."""
        if self._mask_store is None:
            return False, None
        idx = rec.frame_idx
        target_flag_raw = rec.prev_key_flag if reverse else rec.new_key_flag
        target_state = rec.prev_strip_state if reverse else rec.new_strip_state

        if target_flag_raw is None:
            self._mask_store.delete_mask(idx)
            self._strip_states.pop(idx, None)
            return True, None

        patch_bytes = rec.before_zlib if reverse else rec.after_zlib
        kflag: KeyFlag = "locked" if target_flag_raw == "locked" else "ai"
        if rec.target == "alpha":
            cur = self._mask_store.get_alpha(idx)
            base = (
                cur
                if cur is not None
                else np.zeros((self._mask_store.height, self._mask_store.width), dtype=np.uint8)
            )
            restored = apply_patch(base, rec.roi, patch_bytes)
            self._mask_store.put_alpha(idx, restored)
            bin_u8 = np.ascontiguousarray((restored > 127).astype(np.uint8) * np.uint8(255))
            self._mask_store.put_mask(idx, bin_u8, key_flag=kflag, force=True)
        else:
            cur = self._mask_store.get_mask(idx)
            base = (
                cur
                if cur is not None
                else np.zeros((self._mask_store.height, self._mask_store.width), dtype=np.uint8)
            )
            restored = apply_patch(base, rec.roi, patch_bytes)
            self._mask_store.put_mask(idx, restored, key_flag=kflag, force=True)
            self._mask_store.delete_alpha(idx)

        if target_state is None:
            self._strip_states.pop(idx, None)
        else:
            self._strip_states[idx] = target_state
        return True, restored

    def _apply_batch_edit(self, rec: BatchMaskEdit, *, reverse: bool) -> None:
        if self._mask_store is None:
            return
        items = tuple(reversed(rec.edits)) if reverse else rec.edits
        cur_f = self.playback.current_frame
        cur_touched = False
        cur_viewer_mask: NDArray[np.uint8] | None = None
        to_delete: list[int] = []
        to_put: dict[int, tuple[NDArray[np.uint8], KeyFlag]] = {}
        h, w = self._mask_store.height, self._mask_store.width

        for item in items:
            idx = item.frame_idx
            target_flag_raw = item.prev_key_flag if reverse else item.new_key_flag
            target_state = item.prev_strip_state if reverse else item.new_strip_state
            if target_flag_raw is None:
                to_delete.append(idx)
                self._strip_states.pop(idx, None)
                if idx == cur_f:
                    cur_touched = True
                    cur_viewer_mask = None
                continue
            if item.target == "alpha":
                ok, res = self._apply_patch_record(item, reverse=reverse)
                if ok and idx == cur_f:
                    cur_touched = True
                    cur_viewer_mask = res
                continue
            patch_bytes = item.before_zlib if reverse else item.after_zlib
            base = np.zeros((h, w), dtype=np.uint8)
            restored = apply_patch(base, item.roi, patch_bytes)
            kflag: KeyFlag = "locked" if target_flag_raw == "locked" else "ai"
            to_put[idx] = (restored, kflag)
            if target_state is None:
                self._strip_states.pop(idx, None)
            else:
                self._strip_states[idx] = target_state
            if idx == cur_f:
                cur_touched = True
                cur_viewer_mask = restored

        if to_delete:
            self._mask_store.delete_frames_batch(to_delete)
        if to_put:
            self._mask_store.put_masks_batch(to_put, force=True, delete_alpha=True)
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if cur_touched:
            self.viewer_panel.set_mask(cur_viewer_mask)

    def undo_edit(self) -> bool:
        """Revert the most recent mask brush/eraser, range, or prompt edit (M4-04, T-U03)."""
        rec = self._undo_stack.undo()
        if rec is None:
            return False
        if isinstance(rec, PromptEdit):
            if self.playback.current_frame != rec.frame_idx:
                self.playback.set_current_frame(rec.frame_idx, emit=True)
            self._apply_prompt_state(rec.frame_idx, list(rec.before_points), rec.before_box)
            self._project_dirty = True
            return True

        if isinstance(rec, BatchMaskEdit):
            self._apply_batch_edit(rec, reverse=True)
            self._project_dirty = True
            return True

        ok, restored = self._apply_patch_record(rec, reverse=True)
        if not ok:
            return False
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if self.playback.current_frame == rec.frame_idx:
            self.viewer_panel.set_mask(restored)
        self._project_dirty = True
        return True

    def redo_edit(self) -> bool:
        """Re-apply the most recently undone mask, range, or prompt edit (M4-04, T-U03)."""
        rec = self._undo_stack.redo()
        if rec is None:
            return False
        if isinstance(rec, PromptEdit):
            if self.playback.current_frame != rec.frame_idx:
                self.playback.set_current_frame(rec.frame_idx, emit=True)
            self._apply_prompt_state(rec.frame_idx, list(rec.after_points), rec.after_box)
            self._project_dirty = True
            return True

        if isinstance(rec, BatchMaskEdit):
            self._apply_batch_edit(rec, reverse=False)
            self._project_dirty = True
            return True

        ok, restored = self._apply_patch_record(rec, reverse=False)
        if not ok:
            return False
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if self.playback.current_frame == rec.frame_idx:
            self.viewer_panel.set_mask(restored)
        self._project_dirty = True
        return True

    def _active_range_bounds(self) -> tuple[int, int]:
        total = (
            int(self.current_source_info.get("frame_count", 0)) if self.current_source_info else 0
        )
        if total <= 0:
            return 0, -1
        lo = 0 if self.in_frame is None else max(0, min(self.in_frame, total - 1))
        hi = total - 1 if self.out_frame is None else max(0, min(self.out_frame, total - 1))
        return (lo, hi) if lo <= hi else (hi, lo)

    def clear_frame_mask(self, frame_idx: int | None = None) -> bool:
        """Delete binary mask, soft alpha, key flag, and prompts on ``frame_idx`` (M4-05)."""
        if self._mask_store is None:
            return False
        idx = self.playback.current_frame if frame_idx is None else frame_idx
        h, w = self._mask_store.height, self._mask_store.width
        before = self._mask_store.get_mask(idx)
        prev_flag = self._mask_store.get_key_flag(idx)
        prev_strip = self._strip_states.get(idx)
        before_u8 = before if before is not None else np.zeros((h, w), dtype=np.uint8)
        after_u8 = np.zeros((h, w), dtype=np.uint8)
        patch = make_mask_patch_edit(
            idx,
            "mask",
            before_u8,
            after_u8,
            (0, 0, w, h),
            prev_key_flag=prev_flag,
            prev_strip_state=prev_strip,
            new_key_flag=None,
            new_strip_state=None,
        )
        self._undo_stack.push(patch)
        self._mask_store.delete_mask(idx)
        self._frame_prompts.pop(idx, None)
        self._frame_seed_masks.pop(idx, None)
        self._strip_states.pop(idx, None)
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if self.playback.current_frame == idx:
            self.viewer_panel.set_prompts([], None, frame_index=idx)
            self.viewer_panel.set_mask(None)
        self._project_dirty = True
        return True

    def copy_mask_from_neighbor(self, delta: int = -1) -> bool:
        """Copy mask from ``current_frame + delta`` to current frame, undoable (M4-05)."""
        if self._mask_store is None or self.current_source_info is None:
            return False
        total = int(self.current_source_info.get("frame_count", 0))
        cur = self.playback.current_frame
        src_idx = cur + delta
        if src_idx < 0 or src_idx >= total:
            return False
        src_mask = self._mask_store.get_mask(src_idx)
        if src_mask is None:
            return False
        h, w = self._mask_store.height, self._mask_store.width
        before = self._mask_store.get_mask(cur)
        before_u8 = before if before is not None else np.zeros((h, w), dtype=np.uint8)
        after_u8 = src_mask.copy()
        patch = make_mask_patch_edit(
            cur,
            "mask",
            before_u8,
            after_u8,
            (0, 0, w, h),
            prev_key_flag=self._mask_store.get_key_flag(cur),
            prev_strip_state=self._strip_states.get(cur),
        )
        self._undo_stack.push(patch)
        self._mask_store.put_mask(cur, after_u8, key_flag="locked", force=True)
        self._mask_store.delete_alpha(cur)
        self._strip_states[cur] = "locked"
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        self.viewer_panel.set_mask(after_u8)
        self._project_dirty = True
        return True

    def clear_masks_in_range(self, *, confirm_full: bool = False) -> int:
        """Delete masks, alpha, and key flags in the active In/Out range in one batch (M4-05)."""
        if self._mask_store is None:
            return 0
        if (
            self.in_frame is None
            and self.out_frame is None
            and confirm_full
            and self._show_error_dialogs
        ):
            ans = QMessageBox.question(
                self,
                "Clear All Masks?",
                "No In/Out range is set. Clear all masks across the entire clip?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return 0
        lo, hi = self._active_range_bounds()
        if hi < lo:
            return 0
        h, w = self._mask_store.height, self._mask_store.width
        after_u8 = np.zeros((h, w), dtype=np.uint8)
        existing_map = self._mask_store.get_masks_in_range(lo, hi)
        edits: list[MaskPatchEdit] = []
        to_delete: list[int] = []
        for idx in range(lo, hi + 1):
            before = existing_map.get(idx)
            prev_flag = self._mask_store.get_key_flag(idx)
            has_a = self._mask_store.has_alpha(idx)
            if before is None and prev_flag is None and not has_a:
                continue
            before_u8 = before if before is not None else np.zeros((h, w), dtype=np.uint8)
            edits.append(
                make_mask_patch_edit(
                    idx,
                    "mask",
                    before_u8,
                    after_u8,
                    (0, 0, w, h),
                    prev_key_flag=prev_flag,
                    prev_strip_state=self._strip_states.get(idx),
                    new_key_flag=None,
                    new_strip_state=None,
                )
            )
            to_delete.append(idx)
            self._frame_prompts.pop(idx, None)
            self._frame_seed_masks.pop(idx, None)
            self._strip_states.pop(idx, None)
        if not edits:
            return 0
        self._mask_store.delete_frames_batch(to_delete)
        self._undo_stack.push(BatchMaskEdit(tuple(edits)))
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        cur = self.playback.current_frame
        if lo <= cur <= hi:
            self.viewer_panel.set_prompts([], None, frame_index=cur)
            self.viewer_panel.set_mask(None)
        self._project_dirty = True
        return len(edits)

    def fill_mask_gaps_in_range(self) -> int:
        """AI-track empty contiguous mask gaps inside the active In/Out range (M4-05)."""
        if self._mask_store is None or self.current_source_info is None:
            return 0
        if not self.hardware.ai_ready:
            self._show_error(
                "AI Unavailable",
                self.ai_disabled_reason or "GPU unavailable for AI gap tracking.",
            )
            return 0
        lo, hi = self._active_range_bounds()
        if hi < lo:
            return 0
        total_frames = int(self.current_source_info["frame_count"])
        scan_lo = max(0, lo - 1)
        scan_hi = min(total_frames - 1, hi + 1)
        existing_map = self._mask_store.get_masks_in_range(scan_lo, scan_hi)
        non_empty = [f for f, m in existing_map.items() if int(np.count_nonzero(m)) > 0]
        gaps = find_mask_gaps(lo, hi, non_empty, total_frames=total_frames)
        if not gaps:
            self.jobs_label.setText("JOBS: No fillable mask gaps in range")
            return 0

        steps: list[tuple[SegmentPlan, int, tuple[int, int]]] = []
        total_gap_frames = 0
        for gap in gaps:
            total_gap_frames += gap.count
            p_lo = min(gap.seed_frame, gap.gap_start)
            p_hi = max(gap.seed_frame, gap.gap_end)
            segs = plan_segments(p_lo, p_hi, anchor_frame=gap.seed_frame, max_segment_frames=300)
            for seg in segs:
                steps.append((seg, gap.seed_frame, (gap.gap_start, gap.gap_end)))

        self._launch_tracking_job("Fill Mask Gaps", steps, total_gap_frames)
        return total_gap_frames

    def undo_prompt(self) -> None:
        if self.undo_edit():
            return
        idx = self.playback.current_frame
        pts, box = self._frame_prompts.get(idx, ([], None))
        if pts:
            new_pts = pts[:-1]
            if new_pts or box is not None:
                self._frame_prompts[idx] = (new_pts, box)
                self._prompt_reset_frames.add(idx)
                self.viewer_panel.set_prompts(new_pts, box, frame_index=idx)
                self._run_prompt_async(idx)
            else:
                self.clear_frame_prompts()
        elif box is not None:
            self.clear_frame_prompts()

    def clear_frame_prompts(self) -> None:
        idx = self.playback.current_frame
        self._frame_prompts.pop(idx, None)
        self._frame_seed_masks.pop(idx, None)
        self._prompt_reset_frames.add(idx)
        self.viewer_panel.set_prompts([], None, frame_index=idx)
        self.viewer_panel.set_mask(None)
        if self._mask_store is not None:
            self._mask_store.delete_mask(idx)
        self._strip_states.pop(idx, None)
        self.timeline_bar.strip.set_frame_states(self._strip_states)

    def _ensure_tracker_loaded(self, session: SessionHandle) -> None:
        with self._tracker_load_lock:
            if self._tracker_loaded and self.supervisor.is_running("tracker"):
                return
            # D-07: stop matting GPU worker before starting tracker
            if self.supervisor.is_running("matting"):
                self._status_msg_sig.emit("JOBS: Stopping matting worker (D-07)...")
                self.supervisor.stop_worker("matting", timeout=2.0)
                self._matting_loaded = False
            self._tracker_loaded = False
            self._loaded_tracker_seg = None
            self._status_msg_sig.emit("JOBS: Loading EdgeTAM model (first run)...")
            if not self.supervisor.is_running("tracker"):
                self.supervisor.start_worker("tracker", handshake_timeout=30.0)
            self.supervisor.send_command(
                "tracker",
                "track.load",
                {"vram_cap_gb": self.config.vram_cap_gb, "session_id": session.session_id},
            ).result(timeout=90.0)
            self._tracker_loaded = True

    def _force_stop_matting_worker(self) -> None:
        """Stop or kill the matting worker promptly so cancel never hangs (T-U02)."""
        if not self.supervisor.is_running("matting"):
            self._matting_loaded = False
            self._matting_loaded_budget_mp = None
            self._matte_done_event.set()
            return
        if self._matting_loaded:
            with contextlib.suppress(Exception):
                self.supervisor.send_command("matting", "matte.cancel", {}).result(timeout=0.6)
            if self._matte_done_event.wait(timeout=0.5):
                return
        with contextlib.suppress(Exception):
            self.supervisor.stop_worker("matting", timeout=0.4)
        self._matting_loaded = False
        self._matting_loaded_budget_mp = None
        self._matte_done_event.set()

    def _ensure_matting_loaded(
        self,
        budget_mp: float,
        *,
        ctx: JobContext | None = None,
    ) -> None:
        with self._matting_load_lock:
            if ctx is not None:
                ctx.check_cancelled()
            if (
                self._matting_loaded
                and self.supervisor.is_running("matting")
                and self._matting_loaded_budget_mp is not None
                and abs(self._matting_loaded_budget_mp - float(budget_mp)) < 1e-6
            ):
                return
            # D-07: stop tracker GPU worker before starting matting
            if self.supervisor.is_running("tracker"):
                self._status_msg_sig.emit("JOBS: Stopping tracker worker (D-07)...")
                self.supervisor.stop_worker("tracker", timeout=2.0)
                self._tracker_loaded = False
                self._loaded_tracker_seg = None
            if ctx is not None:
                ctx.check_cancelled()
            self._matting_loaded = False
            self._matting_loaded_budget_mp = None
            self._status_msg_sig.emit("JOBS: Loading matting model...")
            if not self.supervisor.is_running("matting"):
                self.supervisor.start_worker(
                    "matting",
                    handshake_timeout=30.0,
                    cancel_event=ctx.cancel_event if ctx is not None else None,
                )
            if ctx is not None:
                ctx.check_cancelled()
            fut = self.supervisor.send_command(
                "matting",
                "matte.load",
                {"vram_cap_gb": self.config.vram_cap_gb, "budget_mp": budget_mp},
            )
            deadline = time.monotonic() + 120.0
            while True:
                if ctx is not None and ctx.cancelled:
                    with contextlib.suppress(Exception):
                        self.supervisor.stop_worker("matting", timeout=0.3)
                    self._matting_loaded = False
                    self._matting_loaded_budget_mp = None
                    raise CancelledError("Matting cancelled during model load")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    with contextlib.suppress(Exception):
                        self.supervisor.stop_worker("matting", timeout=0.3)
                    self._matting_loaded = False
                    self._matting_loaded_budget_mp = None
                    raise FutureTimeoutError("Timed out loading matting model")
                try:
                    fut.result(timeout=min(0.05, remaining))
                    break
                except FutureTimeoutError:
                    continue
            self._matting_loaded = True
            self._matting_loaded_budget_mp = float(budget_mp)

    def _on_matting_quality_changed(self, budget_mp: float) -> None:
        self.config = dataclasses.replace(self.config, matting_budget_mp=float(budget_mp))

    def _run_prompt_async(self, frame_idx: int) -> None:
        if (
            self.current_source_info is None
            or self._active_session is None
            or self._mask_store is None
        ):
            return
        session = self._active_session
        store = self._mask_store
        pts_init, box_init = self._frame_prompts.get(frame_idx, ([], None))
        if not pts_init and box_init is None:
            return

        with self._prompt_lock:
            if self._prompt_inflight:
                self._pending_prompt_frame = frame_idx
                return
            self._prompt_inflight = True
            self._pending_prompt_frame = None

        def _worker_prompt() -> None:
            target_frame: int | None = frame_idx
            try:
                while target_frame is not None:
                    if self._cleaned_up or self._active_session is not session:
                        break
                    try:
                        pts, box = self._frame_prompts.get(target_frame, ([], None))
                        if pts or box is not None:
                            self._ensure_tracker_loaded(session)
                            seg = self._loaded_tracker_seg
                            if seg != (target_frame, 1):
                                seg_dir = session.session_dir / f"track_prompt_{target_frame}"
                                self._status_msg_sig.emit("JOBS: Preparing frame...")
                                self.supervisor.send_command(
                                    "media",
                                    "media.proxy_segment",
                                    {
                                        "start": target_frame,
                                        "count": 1,
                                        "dir": str(seg_dir),
                                    },
                                ).result(timeout=90.0)
                                self._status_msg_sig.emit("JOBS: Initializing tracker...")
                                self.supervisor.send_command(
                                    "tracker",
                                    "track.open_segment",
                                    {
                                        "dir": str(seg_dir),
                                        "start": target_frame,
                                        "count": 1,
                                    },
                                ).result(timeout=90.0)
                                self._loaded_tracker_seg = (target_frame, 1)

                            pts, box = self._frame_prompts.get(target_frame, ([], None))
                            if pts or box is not None:
                                self._status_msg_sig.emit("JOBS: Computing mask...")
                                reset_logits = target_frame in self._prompt_reset_frames
                                self._prompt_reset_frames.discard(target_frame)
                                payload: dict[str, Any] = {
                                    "frame": target_frame,
                                    "clear_old_points": True,
                                    "reset_frame_logits": reset_logits,
                                }
                                if pts:
                                    payload["points"] = [
                                        {"x": x, "y": y, "label": lbl} for x, y, lbl in pts
                                    ]
                                if box is not None:
                                    payload["box"] = [box[0], box[1], box[2], box[3]]

                                seed_arr = self._frame_seed_masks.get(target_frame)
                                if seed_arr is not None:
                                    with ShmSenderChannel(
                                        session.session_id, "prompt_seed"
                                    ) as seed_chan:
                                        s_desc = seed_chan.send_frame(
                                            seed_arr.tobytes(),
                                            w=seed_arr.shape[1],
                                            h=seed_arr.shape[0],
                                            fmt="gray8",
                                        )
                                        payload["seed_mask"] = s_desc.to_dict()
                                        res = self.supervisor.send_command(
                                            "tracker", "track.prompt", payload
                                        ).result(timeout=30.0)
                                        seed_chan.ack(s_desc.shm)
                                else:
                                    res = self.supervisor.send_command(
                                        "tracker", "track.prompt", payload
                                    ).result(timeout=30.0)
                                desc = FrameDescriptor.from_dict(res.payload["mask"])
                                raw = read_shm_frame(desc)
                                self.supervisor.send_command(
                                    "tracker", "shm.ack", {"shm": desc.shm}
                                )
                                mask_u8 = (
                                    np.frombuffer(raw, dtype=np.uint8)
                                    .reshape((desc.h, desc.w))
                                    .copy()
                                )
                                self._prompt_mask_sig.emit(target_frame, mask_u8)
                                self._status_msg_sig.emit("JOBS: idle")
                                store.put_mask(target_frame, mask_u8, key_flag="locked", force=True)
                    except VmtError as exc:
                        self._prompt_failed_sig.emit(format_error_for_user(exc))
                    except Exception as exc:
                        self._prompt_failed_sig.emit(
                            format_error_for_user(exception_to_vmt_error(exc))
                        )

                    with self._prompt_lock:
                        if (
                            self._pending_prompt_frame is not None
                            and not self._cleaned_up
                            and self._active_session is session
                        ):
                            target_frame = self._pending_prompt_frame
                            self._pending_prompt_frame = None
                        else:
                            target_frame = None
            finally:
                with self._prompt_lock:
                    self._prompt_inflight = False
                    self._pending_prompt_frame = None

        threading.Thread(target=_worker_prompt, name="vmt-prompt", daemon=True).start()

    def start_tracking(
        self,
        mode: Literal["smart", "forward", "backward", "range", "full", "span"] = "smart",
    ) -> str:
        """Run segmented EdgeTAM propagation on ``JobManager`` (M3-11, M4-02, FR-T02, FR-T03)."""
        if not self.hardware.ai_ready:
            self._show_error("AI Unavailable", self.ai_disabled_reason or "GPU unavailable.")
            return ""
        if (
            self.current_source_info is None
            or self._active_session is None
            or self._mask_store is None
        ):
            raise RuntimeError("No open clip session for tracking")

        info = dict(self.current_source_info)
        store = self._mask_store
        total_frames = int(info["frame_count"])
        cur = self.playback.current_frame
        has_io_range = self.in_frame is not None or self.out_frame is not None
        write_lo, write_hi = (
            (0, total_frames - 1) if mode == "full" else self._active_range_bounds()
        )
        if write_hi < write_lo:
            return ""

        if mode == "forward":
            target_lo = max(write_lo, cur) if write_lo <= cur <= write_hi else write_lo
            target_hi = write_hi
        elif mode == "backward":
            target_lo = write_lo
            target_hi = min(write_hi, cur) if write_lo <= cur <= write_hi else write_hi
        else:
            target_lo, target_hi = write_lo, write_hi

        def _has_seed(fidx: int) -> bool:
            if fidx < 0 or fidx >= total_frames:
                return False
            pts_f, box_f = self._frame_prompts.get(fidx, ([], None))
            if pts_f or box_f is not None:
                return True
            m = store.get_mask(fidx)
            return m is not None and int(np.count_nonzero(m)) > 0

        anchor_f: int | None = None
        if write_lo <= cur <= write_hi:
            if _has_seed(cur):
                anchor_f = cur
            else:
                candidates = [f for f in range(target_lo, target_hi + 1) if _has_seed(f)]
                if candidates:
                    anchor_f = min(candidates, key=lambda f: abs(f - cur))
                else:
                    adj = [b for b in (write_lo - 1, write_hi + 1) if _has_seed(b)]
                    if mode == "forward" and (write_lo - 1) in adj:
                        anchor_f = write_lo - 1
                    elif mode == "backward" and (write_hi + 1) in adj:
                        anchor_f = write_hi + 1
                    elif adj:
                        anchor_f = min(adj, key=lambda b: (abs(b - cur), b))
                    else:
                        self._show_error(
                            "No Prompts",
                            "Add at least one prompt point, box, or mask before tracking.",
                        )
                        return ""
        else:
            if (cur == write_lo - 1 or cur == write_hi + 1) and _has_seed(cur):
                anchor_f = cur
            else:
                candidates = [f for f in range(target_lo, target_hi + 1) if _has_seed(f)]
                if candidates:
                    anchor_f = min(candidates, key=lambda f: abs(f - cur))
                elif has_io_range:
                    self._show_error(
                        "Playhead Outside Range",
                        f"Playhead (frame {cur}) is outside active Range "
                        f"{write_lo}–{write_hi}. Move inside the range or click Clear Range.",
                    )
                    return ""
                else:
                    self._show_error(
                        "No Prompts",
                        "Add at least one prompt point, box, or mask before tracking.",
                    )
                    return ""

        assert anchor_f is not None
        plan_lo = min(target_lo, anchor_f)
        plan_hi = max(target_hi, anchor_f)

        # M4-02: Bound span-limited re-propagation by other locked keyframes & scene cuts
        if mode in ("smart", "span", "forward", "backward"):
            locked_keys = [
                f
                for f, flag in store.list_states().items()
                if flag == "locked" and write_lo <= f <= write_hi
            ]
            if anchor_f < write_lo:
                span_dir = "forward"
            elif anchor_f > write_hi:
                span_dir = "backward"
            elif mode == "forward":
                span_dir = "forward"
            elif mode == "backward":
                span_dir = "backward"
            else:
                span_dir = "both"
            plan_lo, plan_hi = compute_correction_span(
                anchor_f,
                plan_lo,
                plan_hi,
                locked_frames=locked_keys,
                scene_cuts=self._scene_cuts,
                direction=span_dir,
            )

        eff_lo = max(write_lo, plan_lo)
        eff_hi = min(write_hi, plan_hi)
        if eff_hi < eff_lo:
            return ""

        segments = plan_segments(plan_lo, plan_hi, anchor_frame=anchor_f, max_segment_frames=300)
        steps = [(seg, anchor_f, (eff_lo, eff_hi)) for seg in segments]
        return self._launch_tracking_job(f"Track {mode}", steps, eff_hi - eff_lo + 1)

    def _launch_tracking_job(
        self,
        job_name: str,
        steps: list[tuple[SegmentPlan, int, tuple[int, int]]],
        total_display_frames: int,
    ) -> str:
        """Execute planned ``(SegmentPlan, anchor_frame, write_bounds)`` steps on ``JobManager``."""
        if self._active_session is None or self._mask_store is None or not steps:
            return ""
        session = self._active_session
        store = self._mask_store

        self._track_run_seq += 1
        run_id = self._track_run_seq
        self._active_track_run_id = run_id
        self._cancelling_track = False
        self._last_track_preview_t = 0.0

        self.tools_panel.set_tracking_active(True)
        self.export_progress_bar.setRange(0, max(1, total_display_frames))
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.setVisible(True)
        self.cancel_job_btn.setText("Cancel")
        self.cancel_job_btn.setEnabled(True)
        self.cancel_job_btn.setVisible(True)
        self.jobs_label.setText("JOBS: Tracking (0%)")

        def _force_cancel() -> None:
            if self.supervisor.is_running("tracker"):
                with contextlib.suppress(Exception):
                    self.supervisor.send_command("tracker", "track.cancel", {}).result(timeout=1.0)
                if not self._track_done_event.wait(timeout=0.5):
                    with contextlib.suppress(Exception):
                        self.supervisor.stop_worker("tracker", timeout=0.5)
                    self._tracker_loaded = False
                    self._loaded_tracker_seg = None
                    self._track_done_event.set()

        def _run_track(ctx: JobContext) -> None:
            total_tracked = 0
            was_cancelled = False
            try:
                ctx.check_cancelled()
                self._ensure_tracker_loaded(session)
                ctx.check_cancelled()
                with ShmSenderChannel(session.session_id, "track_ho") as ho_chan:
                    for step_idx, (seg, anchor_f, write_bounds) in enumerate(steps):
                        ctx.check_cancelled()
                        self._active_track_write_bounds = write_bounds
                        seg_dir = session.session_dir / f"track_seg_{step_idx}_{seg.segment_index}"
                        self.supervisor.send_command(
                            "media",
                            "media.proxy_segment",
                            {"start": seg.start_frame, "count": seg.count, "dir": str(seg_dir)},
                        ).result(timeout=90.0)
                        ctx.check_cancelled()
                        self.supervisor.send_command(
                            "tracker",
                            "track.open_segment",
                            {"dir": str(seg_dir), "start": seg.start_frame, "count": seg.count},
                        ).result(timeout=90.0)
                        self._loaded_tracker_seg = (seg.start_frame, seg.count)
                        ctx.check_cancelled()

                        seed_frame = (
                            seg.handoff_from_frame
                            if seg.handoff_from_frame is not None
                            else anchor_f
                        )
                        ho_mask = store.get_mask(seed_frame)
                        if ho_mask is not None and int(np.count_nonzero(ho_mask)) > 0:
                            in_desc = ho_chan.send_frame(
                                ho_mask.tobytes(), w=store.width, h=store.height, fmt="gray8"
                            )
                            p_res = self.supervisor.send_command(
                                "tracker",
                                "track.prompt",
                                {"frame": seed_frame, "mask": in_desc.to_dict()},
                            ).result(timeout=30.0)
                            ho_chan.ack(in_desc.shm)
                        elif seg.handoff_from_frame is not None:
                            logger.warning(
                                "Stopping multi-segment track: empty handoff mask at frame %d",
                                seed_frame,
                            )
                            break
                        else:
                            pts, box = self._frame_prompts.get(seed_frame, ([], None))
                            if not pts and box is None:
                                logger.warning(
                                    "Skipping segment: no prompt or mask at seed frame %d",
                                    seed_frame,
                                )
                                break
                            payload: dict[str, Any] = {"frame": seed_frame}
                            if pts:
                                payload["points"] = [
                                    {"x": x, "y": y, "label": lbl} for x, y, lbl in pts
                                ]
                            if box is not None:
                                payload["box"] = [box[0], box[1], box[2], box[3]]
                            p_res = self.supervisor.send_command(
                                "tracker", "track.prompt", payload
                            ).result(timeout=30.0)
                        p_desc = FrameDescriptor.from_dict(p_res.payload["mask"])
                        _ = read_shm_frame(p_desc)
                        self.supervisor.send_command("tracker", "shm.ack", {"shm": p_desc.shm})
                        ctx.check_cancelled()

                        prop_from = seg.start_frame if seg.direction == "forward" else seg.end_frame
                        prop_to = seg.end_frame if seg.direction == "forward" else seg.start_frame
                        self._track_done_event.clear()
                        self._track_error_msg = None
                        self.supervisor.send_command(
                            "tracker",
                            "track.propagate",
                            {"from": prop_from, "to": prop_to, "direction": seg.direction},
                        ).result(timeout=5.0)

                        while not self._track_done_event.wait(timeout=0.05):
                            if ctx.cancelled:
                                with contextlib.suppress(Exception):
                                    self.supervisor.send_command(
                                        "tracker", "track.cancel", {}
                                    ).result(timeout=1.0)
                                if not self._track_done_event.wait(timeout=0.5):
                                    with contextlib.suppress(Exception):
                                        self.supervisor.stop_worker("tracker", timeout=0.5)
                                    self._tracker_loaded = False
                                was_cancelled = True
                                break

                        if self._track_error_msg:
                            raise RuntimeError(self._track_error_msg)
                        total_tracked += seg.count
                        if self.supervisor.is_running("tracker"):
                            with contextlib.suppress(Exception):
                                self.supervisor.send_command(
                                    "tracker", "track.close_segment", {}
                                ).result(timeout=5.0)
                        self._loaded_tracker_seg = None
                        if was_cancelled or ctx.cancelled:
                            was_cancelled = True
                            break
                self._active_track_write_bounds = None
                self._track_done_sig.emit(run_id, total_tracked, was_cancelled)
            except CancelledError:
                self._loaded_tracker_seg = None
                self._active_track_write_bounds = None
                if self.supervisor.is_running("tracker"):
                    with contextlib.suppress(Exception):
                        self.supervisor.send_command("tracker", "track.close_segment", {}).result(
                            timeout=2.0
                        )
                self._track_done_sig.emit(run_id, total_tracked, True)
                raise
            except VmtError as exc:
                self._loaded_tracker_seg = None
                self._active_track_write_bounds = None
                self._track_failed_sig.emit(run_id, "Tracking Failed", format_error_for_user(exc))
                raise
            except Exception as exc:
                self._loaded_tracker_seg = None
                self._active_track_write_bounds = None
                err = exception_to_vmt_error(exc)
                self._track_failed_sig.emit(run_id, "Tracking Failed", format_error_for_user(err))
                raise

        job_id = self.jobs.submit(
            job_name,
            _run_track,
            uses_gpu=True,
            on_force_cancel=_force_cancel,
        )
        self._active_job_id = job_id
        return job_id

    def _on_prompt_mask_ui(self, frame_idx: int, mask_obj: object) -> None:
        mask_u8: NDArray[np.uint8] = mask_obj  # type: ignore[assignment]
        self._strip_states[frame_idx] = "locked"
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if self.playback.current_frame == frame_idx:
            self.viewer_panel.set_mask(mask_u8)

    def _on_track_mask_ui(
        self, run_id: int, frame_idx: int, mask_obj: object, area_px: int
    ) -> None:
        if run_id != self._active_track_run_id or self._cancelling_track:
            return
        if area_px <= 0:
            self._strip_states[frame_idx] = "lost"
        elif self._mask_store is not None and self._mask_store.get_key_flag(frame_idx) == "locked":
            self._strip_states[frame_idx] = "locked"
        else:
            self._strip_states[frame_idx] = "ai"

        now = time.perf_counter()
        if now - self._last_track_preview_t >= 0.11:
            self._last_track_preview_t = now
            self.timeline_bar.strip.set_frame_states(self._strip_states)
            self.playback.set_current_frame(frame_idx, emit=False)
            self.timeline_bar.set_current_frame(frame_idx)
            self.media_bridge.request_frame(frame_idx)

    def _on_track_progress_ui(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        if run_id != self._active_track_run_id or self._cancelling_track:
            return
        self.export_progress_bar.setMaximum(max(1, total))
        self.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self.jobs_label.setText(f"JOBS: Tracking {pct}% · {eta_text}")

    def _on_track_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        if run_id != self._active_track_run_id:
            return
        self._active_track_run_id = None
        self._active_track_write_bounds = None
        self._cancelling_track = False
        self.tools_panel.set_tracking_active(False)
        self._reset_export_bar()
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if self.current_source_info is not None:
            self.media_bridge.request_frame(self.playback.current_frame)
        self.jobs_label.setText("JOBS: Track cancelled" if cancelled else "JOBS: Tracking done")

    def _on_track_failed_ui(self, run_id: int, title: str, message: str) -> None:
        if run_id != self._active_track_run_id:
            return
        was_cancelling = self._cancelling_track
        self._active_track_run_id = None
        self._active_track_write_bounds = None
        self._cancelling_track = False
        self.tools_panel.set_tracking_active(False)
        self._reset_export_bar()
        if was_cancelling:
            self.jobs_label.setText("JOBS: Track cancelled")
            return
        self._show_error(title, message)

    def _run_matting_range_blocking(
        self,
        ctx: JobContext,
        session: SessionHandle,
        store: MaskStore,
        start_f: int,
        end_f: int,
        full_w: int,
        full_h: int,
        budget_mp: float,
        *,
        run_id: int | None = None,
    ) -> tuple[int, bool]:
        """Run planned MatAnyone 2 chunks sequentially on ``[start_f, end_f]``."""
        chunks = plan_matting_chunks(
            start_f,
            end_f,
            lambda idx: store.get_mask(idx),
            store.width,
            store.height,
            full_w,
            full_h,
            budget_mp=budget_mp,
        )
        non_empty = [c for c in chunks if not c.empty and c.crop_box is not None]
        if not non_empty:
            return 0, False

        self._ensure_matting_loaded(budget_mp, ctx=ctx)
        total_refined = 0
        was_cancelled = False
        tail_full_alphas: dict[int, NDArray[np.uint8]] = {}

        for plan in chunks:
            ctx.check_cancelled()
            if plan.empty or plan.crop_box is None:
                tail_full_alphas.clear()
                continue

            matte_dir = session.session_dir / f"matte_{plan.chunk_index}"
            in_dir = matte_dir / "in"
            out_dir = matte_dir / "out"
            matte_dir.mkdir(parents=True, exist_ok=True)
            first_mask_png = matte_dir / "first_mask.png"

            try:
                if plan.overlap_prev > 0 and plan.seed_frame in tail_full_alphas:
                    seed_crop = prepare_seed_alpha_crop(
                        tail_full_alphas[plan.seed_frame],
                        plan.crop_box,
                        plan.matte_w,
                        plan.matte_h,
                    )
                else:
                    seed_mask = store.get_mask(plan.seed_frame)
                    if seed_mask is None:
                        continue
                    seed_crop = prepare_first_mask_crop(
                        seed_mask,
                        plan.crop_box,
                        plan.matte_w,
                        plan.matte_h,
                        full_w,
                        full_h,
                    )
                cv2.imwrite(str(first_mask_png), seed_crop)

                crop_batch_size = 4
                for sub_offset in range(0, plan.count, crop_batch_size):
                    ctx.check_cancelled()
                    batch_n = min(crop_batch_size, plan.count - sub_offset)
                    crop_fut = self.supervisor.send_command(
                        "media",
                        "media.crop_chunk",
                        {
                            "start": plan.start_frame + sub_offset,
                            "count": batch_n,
                            "box": plan.crop_box.to_list(),
                            "out_w": plan.matte_w,
                            "out_h": plan.matte_h,
                            "dir": str(in_dir),
                            "file_offset": sub_offset,
                        },
                    )
                    crop_deadline = time.monotonic() + 180.0
                    while True:
                        if ctx.cancelled:
                            raise CancelledError("Matting cancelled during crop preparation")
                        rem = crop_deadline - time.monotonic()
                        if rem <= 0.0:
                            raise FutureTimeoutError("Timed out preparing matting crop chunk")
                        try:
                            crop_fut.result(timeout=min(0.05, rem))
                            break
                        except FutureTimeoutError:
                            continue
                ctx.check_cancelled()

                self._matte_done_event.clear()
                self._matte_error_msg = None
                self.supervisor.send_command(
                    "matting",
                    "matte.run_chunk",
                    {
                        "in_dir": str(in_dir),
                        "first_mask_png": str(first_mask_png),
                        "out_dir": str(out_dir),
                        "count": plan.count,
                        "warmup": 2,
                    },
                ).result(timeout=10.0)

                while not self._matte_done_event.wait(timeout=0.05):
                    if ctx.cancelled:
                        self._force_stop_matting_worker()
                        was_cancelled = True
                        break

                if self._matte_error_msg:
                    raise RuntimeError(self._matte_error_msg)
                if was_cancelled or ctx.cancelled:
                    was_cancelled = True
                    break

                for offset in range(plan.count):
                    ctx.check_cancelled()
                    alpha_crop_raw = cv2.imread(
                        str(out_dir / f"{offset:05d}.png"), cv2.IMREAD_GRAYSCALE
                    )
                    if alpha_crop_raw is None:
                        continue
                    alpha_crop = np.ascontiguousarray(alpha_crop_raw, dtype=np.uint8)
                    full_rgb: NDArray[np.uint8] | None = None
                    if self.config.refine_edges:
                        f_desc = FrameDescriptor.from_dict(
                            self.supervisor.send_command(
                                "media", "media.full_frame", {"index": plan.start_frame + offset}
                            )
                            .result(timeout=30.0)
                            .payload
                        )
                        f_raw = read_shm_frame(f_desc)
                        self.supervisor.send_command("media", "shm.ack", {"shm": f_desc.shm})
                        full_rgb = (
                            np.frombuffer(f_raw, dtype=np.uint8)
                            .reshape((f_desc.h, f_desc.w, 3))
                            .copy()
                        )
                    full_alpha = paste_alpha_to_full_frame(
                        alpha_crop,
                        plan.crop_box,
                        full_w,
                        full_h,
                        full_rgb=full_rgb,
                        refine_edges=self.config.refine_edges,
                    )
                    fidx = plan.start_frame + offset
                    if offset < plan.overlap_prev and fidx in tail_full_alphas:
                        full_alpha = blend_overlap_alpha(
                            tail_full_alphas[fidx],
                            full_alpha,
                            offset,
                            plan.overlap_prev,
                        )
                    tail_full_alphas[fidx] = full_alpha
                    if full_alpha.shape != (store.height, store.width):
                        resized = cv2.resize(
                            full_alpha,
                            (store.width, store.height),
                            interpolation=cv2.INTER_AREA,
                        )
                        proxy_alpha = np.ascontiguousarray(resized, dtype=np.uint8)
                    else:
                        proxy_alpha = full_alpha
                    store.put_alpha(fidx, proxy_alpha)
                    total_refined += 1
                    if run_id is not None:
                        self._matte_frame_sig.emit(run_id, fidx, proxy_alpha)
                # Keep only the tail frames needed to seed/crossfade the next chunk
                keep_start = max(plan.start_frame, plan.end_frame - DEFAULT_CHUNK_OVERLAP + 1)
                tail_full_alphas = {k: v for k, v in tail_full_alphas.items() if k >= keep_start}
            finally:
                shutil.rmtree(matte_dir, ignore_errors=True)

        return total_refined, was_cancelled

    def preview_matte_24f(
        self,
        *,
        count: int = 24,
        budget_mp: float | None = None,
    ) -> str:
        """Run a 1-click Final Quality preview over ``count`` frames from playhead (FR-F05)."""
        if not self.hardware.ai_ready:
            self._show_error("AI Unavailable", self.ai_disabled_reason or "GPU unavailable.")
            return ""
        if (
            self.current_source_info is None
            or self._active_session is None
            or self._mask_store is None
        ):
            return ""
        total_frames = int(self.current_source_info.get("frame_count", 0))
        if total_frames <= 0:
            return ""
        start_f = max(0, min(self.playback.current_frame, total_frames - 1))
        end_f = min(total_frames - 1, start_f + max(1, count) - 1)
        return self.start_matting(start_frame=start_f, end_frame=end_f, budget_mp=budget_mp)

    def start_matting(
        self,
        start_frame: int | None = None,
        end_frame: int | None = None,
        *,
        budget_mp: float | None = None,
    ) -> str:
        """Run Final Quality MatAnyone 2 refinement on tracked frames (M5-04, D-07)."""
        if not self.hardware.ai_ready:
            self._show_error("AI Unavailable", self.ai_disabled_reason or "GPU unavailable.")
            return ""
        if (
            self.current_source_info is None
            or self._active_session is None
            or self._mask_store is None
        ):
            raise RuntimeError("No open clip session for matting")

        info = dict(self.current_source_info)
        session = self._active_session
        store = self._mask_store
        total_frames = int(info["frame_count"])
        full_w = int(info["display_w"])
        full_h = int(info["display_h"])

        if start_frame is not None and end_frame is not None:
            start_f, end_f = start_frame, end_frame
        elif self.in_frame is not None or self.out_frame is not None:
            lo = 0 if self.in_frame is None else max(0, min(self.in_frame, total_frames - 1))
            hi = (
                total_frames - 1
                if self.out_frame is None
                else max(0, min(self.out_frame, total_frames - 1))
            )
            start_f, end_f = min(lo, hi), max(lo, hi)
        else:
            start_f, end_f = 0, total_frames - 1

        has_masks = any(
            (m := store.get_mask(f)) is not None and int(np.count_nonzero(m)) > 0
            for f in range(start_f, end_f + 1)
        )
        if not has_masks:
            self._show_error(
                "No Tracked Masks",
                "Track a subject first before running Final Quality matting.",
            )
            return ""

        resolved_budget = (
            float(budget_mp)
            if budget_mp is not None
            else self.tools_panel.selected_matting_budget_mp()
        )

        self._matte_run_seq += 1
        run_id = self._matte_run_seq
        self._active_matte_run_id = run_id
        self._cancelling_matte = False
        self._thermal_monitor.reset()

        self.tools_panel.set_matting_active(True)
        self.export_progress_bar.setRange(0, max(1, end_f - start_f + 1))
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.setVisible(True)
        self.cancel_job_btn.setText("Cancel")
        self.cancel_job_btn.setEnabled(True)
        self.cancel_job_btn.setVisible(True)
        self.jobs_label.setText("JOBS: Matting (0%)")

        def _run_matte(ctx: JobContext) -> None:
            total_refined = 0
            emitted = False
            try:
                total_refined, was_cancelled = self._run_matting_range_blocking(
                    ctx,
                    session,
                    store,
                    start_f,
                    end_f,
                    full_w,
                    full_h,
                    resolved_budget,
                    run_id=run_id,
                )
                emitted = True
                self._matte_done_sig.emit(run_id, total_refined, was_cancelled)
            except CancelledError:
                emitted = True
                self._matte_done_sig.emit(run_id, total_refined, True)
                raise
            except VmtError as exc:
                emitted = True
                self._matte_failed_sig.emit(run_id, "Matting Failed", format_error_for_user(exc))
                raise
            except Exception as exc:
                err = exception_to_vmt_error(exc)
                emitted = True
                self._matte_failed_sig.emit(run_id, "Matting Failed", format_error_for_user(err))
                raise
            finally:
                if not emitted:
                    self._matte_done_sig.emit(run_id, total_refined, True)

        job_id = self.jobs.submit(
            "Refine Matte",
            _run_matte,
            uses_gpu=True,
            on_force_cancel=self._force_stop_matting_worker,
        )
        self._active_job_id = job_id
        return job_id

    def _on_matte_frame_ui(self, run_id: int, frame_idx: int, alpha_obj: object) -> None:
        if run_id != self._active_matte_run_id or self._cancelling_matte:
            return
        alpha_u8: NDArray[np.uint8] = alpha_obj  # type: ignore[assignment]
        self._strip_states[frame_idx] = "refined"
        self.timeline_bar.strip.set_frame_states(self._strip_states)
        if self.playback.current_frame == frame_idx:
            self.viewer_panel.set_mask(alpha_u8)

    def _on_matte_progress_ui(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        if run_id != self._active_matte_run_id or self._cancelling_matte:
            return
        self.export_progress_bar.setMaximum(max(1, total))
        self.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self.jobs_label.setText(f"JOBS: Matting {pct}% · {eta_text}")

    def _on_matte_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        if run_id != self._active_matte_run_id:
            return
        self._active_matte_run_id = None
        self._cancelling_matte = False
        self.tools_panel.set_matting_active(False)
        self._reset_export_bar()
        self.jobs_label.setText("JOBS: Matting cancelled" if cancelled else "JOBS: Matting done")

    def _on_matte_failed_ui(self, run_id: int, title: str, message: str) -> None:
        if run_id != self._active_matte_run_id:
            return
        was_cancelling = self._cancelling_matte
        self._active_matte_run_id = None
        self._cancelling_matte = False
        self.tools_panel.set_matting_active(False)
        self._reset_export_bar()
        if was_cancelling:
            self.jobs_label.setText("JOBS: Matting cancelled")
            return
        self._show_error(title, message)

    def _on_export_dialog(self) -> None:
        if self.current_source_info is None:
            return
        dlg = ExportDialog(
            self.current_source_info,
            in_frame=self.in_frame,
            out_frame=self.out_frame,
            default_preset=self.config.matte_preset_default,
            default_quality=self.config.quality_default,
            default_budget_mp=self.tools_panel.selected_matting_budget_mp(),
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

        def _default_provider(idx: int, fw: int, fh: int, pfmt: str) -> bytes:
            if pfmt == "gray8" and self._mask_store is not None:
                if request.quality == "final":
                    alpha = self._mask_store.get_alpha(idx)
                    if alpha is not None:
                        if alpha.shape != (fh, fw):
                            up = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_CUBIC)
                            return np.ascontiguousarray(up, dtype=np.uint8).tobytes()
                        return alpha.tobytes()
                stored = self._mask_store.get_mask(idx)
                if stored is not None:
                    if stored.shape != (fh, fw):
                        up = cv2.resize(stored, (fw, fh), interpolation=cv2.INTER_LINEAR)
                        return np.ascontiguousarray(up, dtype=np.uint8).tobytes()
                    return stored.tobytes()
            bpp = 1 if pfmt == "gray8" else (3 if pfmt == "rgb24" else 4)
            return bytes([255]) * (fw * fh * bpp)

        provider = frame_provider if frame_provider is not None else _default_provider

        self.last_error_message = None
        self.last_export_path = None
        self.export_progress_bar.setRange(0, max(1, request.frame_count))
        self.export_progress_bar.setValue(0)
        self.export_progress_bar.setVisible(True)
        self.cancel_job_btn.setText("Cancel")
        self.cancel_job_btn.setEnabled(True)
        self.cancel_job_btn.setVisible(True)
        self.jobs_label.setText(f"JOBS: Exporting {request.dest.name} (0%)")

        def _force_cancel() -> None:
            if self.supervisor.is_running("matting"):
                self._force_stop_matting_worker()
            if self.supervisor.is_running("export"):
                try:
                    self.supervisor.send_command("export", "export.abort", {}).result(timeout=0.8)
                except Exception:
                    with contextlib.suppress(Exception):
                        self.supervisor.stop_worker("export", timeout=0.4)

        def _run_export(ctx: JobContext) -> None:
            partial_path: Path | None = None
            t0 = time.perf_counter()
            emitted = False
            try:
                # Auto-refine tracked frames when Final Quality is selected and alpha is absent
                if (
                    request.quality == "final"
                    and frame_provider is None
                    and self._mask_store is not None
                    and self.hardware.ai_ready
                ):
                    end_f = request.start_frame + request.frame_count - 1
                    needs_matte = any(
                        not self._mask_store.has_alpha(f)
                        and (m := self._mask_store.get_mask(f)) is not None
                        and int(np.count_nonzero(m)) > 0
                        for f in range(request.start_frame, end_f + 1)
                    )
                    if needs_matte:
                        self._status_msg_sig.emit("JOBS: Refining matte (Final Quality)...")
                        _cnt, cancelled_matte = self._run_matting_range_blocking(
                            ctx,
                            session,
                            self._mask_store,
                            request.start_frame,
                            end_f,
                            w,
                            h,
                            request.matting_budget_mp,
                        )
                        if cancelled_matte or ctx.cancelled:
                            raise CancelledError("Export cancelled during matting")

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
                emitted = True
                self._export_done_sig.emit(str(fin.payload["path"]))
            except CancelledError:
                with contextlib.suppress(Exception):
                    if self.supervisor.is_running("export"):
                        self.supervisor.send_command("export", "export.abort", {}).result(
                            timeout=2.0
                        )
                if partial_path is not None:
                    session.clear_partial(partial_path)
                emitted = True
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
                emitted = True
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
                emitted = True
                self._export_failed_sig.emit("Export Failed", format_error_for_user(err))
                raise
            finally:
                if not emitted:
                    self._export_cancelled_sig.emit()

        job_id = self.jobs.submit(
            f"Export {request.dest.name}",
            _run_export,
            on_force_cancel=_force_cancel,
        )
        self._active_job_id = job_id
        return job_id

    def cancel_active_job(self) -> None:
        job_id = self._active_job_id
        if job_id is None:
            return
        self._cancelling_track = True
        self._cancelling_matte = True
        self.cancel_job_btn.setText("Cancelling...")
        self.cancel_job_btn.setEnabled(False)
        if self._active_track_run_id is not None:
            self.tools_panel.set_tracking_cancelling()
        if self._active_matte_run_id is not None:
            self.tools_panel.set_matting_cancelling()
        self.jobs_label.setText("JOBS: Cancelling...")
        threading.Thread(
            target=lambda: self.jobs.cancel(job_id, kill_timeout_sec=0.6),
            name="vmt-cancel",
            daemon=True,
        ).start()

    def _on_export_progress_ui(self, done: int, total: int, eta_text: str) -> None:
        self.export_progress_bar.setMaximum(max(1, total))
        self.export_progress_bar.setValue(done)
        pct = int((done / max(1, total)) * 100)
        self.jobs_label.setText(f"JOBS: Exporting {pct}% · {eta_text}")

    def _reset_export_bar(self) -> None:
        self.export_progress_bar.setVisible(False)
        self.cancel_job_btn.setText("Cancel")
        self.cancel_job_btn.setEnabled(True)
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

    def build_project(self) -> VmtProject:
        """Build a ``VmtProject`` snapshot from the active clip, prompts, and locked keys."""
        if self.current_source_info is None:
            raise RuntimeError("No open clip for project save")
        src_path = Path(str(self.current_source_info["path"]))
        if self._cached_media_ref is None or self._cached_media_ref.path != str(src_path):
            self._cached_media_ref = ProjectMediaRef.from_file(src_path)
        media_ref = self._cached_media_ref

        prompts: list[ProjectPrompt] = []
        for fidx, (pts, box) in sorted(self._frame_prompts.items()):
            prompts.append(ProjectPrompt(frame=fidx, points=tuple(pts), box=box))

        locked_keys: list[ProjectLockedKey] = []
        if self._mask_store is not None:
            for fidx, flag in sorted(self._mask_store.list_states().items()):
                if flag != "locked":
                    continue
                mask_u8 = self._mask_store.get_mask(fidx)
                if mask_u8 is None:
                    continue
                locked_keys.append(
                    ProjectLockedKey(
                        frame=fidx,
                        width=self._mask_store.width,
                        height=self._mask_store.height,
                        mask_rle_zlib_base64=encode_mask_b64(mask_u8),
                    )
                )

        settings = ProjectSettings(
            quality=self.config.quality_default,
            preset=self.config.matte_preset_default,
            matting_budget_mp=self.tools_panel.selected_matting_budget_mp(),
            refine_edges=self.config.refine_edges,
            in_frame=self.in_frame,
            out_frame=self.out_frame,
        )
        return VmtProject(
            version=1,
            media=media_ref,
            prompts=tuple(prompts),
            locked_keys=tuple(locked_keys),
            settings=settings,
        )

    def save_project_file(self, path: Path) -> Path:
        """Atomically save the current session to ``path`` (M4-06, FR-S03)."""
        proj = self.build_project()
        save_project(path, proj)
        self._project_path = path
        self._project_dirty = False
        self.jobs_label.setText(f"JOBS: Saved {path.name}")
        return path

    def _apply_project_data(self, proj: VmtProject) -> None:
        self._frame_prompts.clear()
        for p in proj.prompts:
            self._frame_prompts[p.frame] = (list(p.points), p.box)

        if self._mask_store is not None and proj.locked_keys:
            batch_put: dict[int, tuple[NDArray[np.uint8], KeyFlag]] = {}
            for lk in proj.locked_keys:
                w = lk.width if lk.width > 0 else self._mask_store.width
                h = lk.height if lk.height > 0 else self._mask_store.height
                mask_u8 = decode_mask_b64(lk.mask_rle_zlib_base64, width=w, height=h)
                if mask_u8.shape != (self._mask_store.height, self._mask_store.width):
                    mask_u8 = np.ascontiguousarray(
                        cv2.resize(
                            mask_u8,
                            (self._mask_store.width, self._mask_store.height),
                            interpolation=cv2.INTER_NEAREST,
                        ),
                        dtype=np.uint8,
                    )
                batch_put[lk.frame] = (mask_u8, "locked")
                self._strip_states[lk.frame] = "locked"
            self._mask_store.put_masks_batch(batch_put, force=True)
            self.timeline_bar.strip.set_frame_states(self._strip_states)

        self.in_frame = proj.settings.in_frame
        self.out_frame = proj.settings.out_frame
        self.playback.set_range(self.in_frame, self.out_frame)
        self.timeline_bar.set_range(self.in_frame, self.out_frame)
        self.tools_panel.set_matting_budget_mp(proj.settings.matting_budget_mp)

    def _finish_load_project(
        self,
        proj: VmtProject,
        path: Path,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        media_path = Path(proj.media.path)
        if not media_path.is_file():
            resolved: Path | None = None
            if relink_resolver is not None:
                resolved = relink_resolver(proj)
            elif self._show_error_dialogs:
                chosen, _ = QFileDialog.getOpenFileName(
                    self,
                    f"Relink Missing Media ({media_path.name})",
                    "",
                    "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All Files (*)",
                )
                if chosen:
                    resolved = Path(chosen)
            if resolved is None or not relink_project_media(proj, resolved):
                self._show_error(
                    "Missing Media",
                    f"Source video '{media_path.name}' was not found or did not match.",
                )
                return False
            media_path = resolved

        self._pending_project = proj
        self._project_path = path if path != autosave_path(self.workspace.data_root) else None
        self.open_video(media_path)
        return True

    def load_project_file(
        self,
        path: Path,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        """Load a ``.vmt.json`` project, relinking missing media if needed (M4-06, T-U05)."""
        try:
            proj = load_project(path)
        except VmtError as exc:
            self._show_error("Cannot Open Project", format_error_for_user(exc))
            return False
        return self._finish_load_project(proj, path, relink_resolver=relink_resolver)

    def load_project_file_async(self, path: Path) -> None:
        """Parse ``.vmt.json`` off the Qt main thread before opening media (M4-06)."""
        self.jobs_label.setText(f"JOBS: Opening {path.name}...")

        def _bg() -> None:
            try:
                proj = load_project(path)
                self._project_loaded_sig.emit(proj, str(path))
            except VmtError as exc:
                self._project_load_failed_sig.emit(
                    "Cannot Open Project", format_error_for_user(exc)
                )
            except Exception as exc:
                self._project_load_failed_sig.emit(
                    "Cannot Open Project", format_error_for_user(exception_to_vmt_error(exc))
                )

        threading.Thread(target=_bg, name="vmt-open-project", daemon=True).start()

    def _on_project_loaded_ui(self, proj_obj: object, path_str: str) -> None:
        proj: VmtProject = proj_obj  # type: ignore[assignment]
        self._finish_load_project(proj, Path(path_str))

    def _on_project_load_failed_ui(self, title: str, message: str) -> None:
        self.jobs_label.setText("JOBS: idle")
        self._show_error(title, message)

    def write_autosave(self) -> Path | None:
        """Write crash-safe autosave under ``data_root/autosave/`` (M4-06)."""
        if self.current_source_info is None:
            return None
        p = autosave_path(self.workspace.data_root)
        proj = self.build_project()
        save_project(p, proj)
        self._project_dirty = False
        return p

    def _on_autosave_timer(self) -> None:
        if self._project_dirty and self.current_source_info is not None:
            with contextlib.suppress(Exception):
                self.write_autosave()

    def has_recoverable_autosave(self) -> bool:
        return find_autosave(self.workspace.data_root) is not None

    def recover_autosave(
        self,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        p = find_autosave(self.workspace.data_root)
        if p is None:
            return False
        return self.load_project_file(p, relink_resolver=relink_resolver)

    def dropEvent(self, event: QDropEvent) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.name.endswith(PROJECT_EXT):
                        self.load_project_file_async(p)
                    else:
                        self.open_video(p)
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
        self._autosave_timer.stop()
        clear_autosave(self.workspace.data_root)
        self._tracker_loaded = False
        self._matting_loaded = False
        self._loaded_tracker_seg = None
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
