"""Application shell: single main window, dark theme, lifecycle, settings (M0-11, M1-07..11).

Layout follows docs/07 §1:
- Menu bar (File, Edit, View, Help) + GPU readiness indicator
- Left: Tools placeholder | Center: ViewerWidget | Right: InspectorPanel
- Bottom: TimelineWidget + Jobs & Disk status bar
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QIcon,
    QImage,
    QKeyEvent,
    QResizeEvent,
    QShortcut,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from stridit.app.about_dialog import AboutDialog
from stridit.app.audio_player import AudioPlayer
from stridit.app.controllers.batch_controller import BatchController
from stridit.app.controllers.edit_controller import EditController
from stridit.app.controllers.export_controller import ExportController
from stridit.app.controllers.job_state import MainWindowJobUiAdapter, UiJobStateMachine
from stridit.app.controllers.matte_controller import MatteController
from stridit.app.controllers.project_controller import ProjectController
from stridit.app.controllers.shell_builder import (
    build_menus,
    handle_supervisor_event,
    wire_shortcuts,
    wire_signals,
)
from stridit.app.controllers.track_controller import TrackController
from stridit.app.export_dialog import ExportRequest
from stridit.app.inspector import InspectorPanel
from stridit.app.layers_panel import LayersPanel
from stridit.app.marker_export_dialog import MarkerExportDialog
from stridit.app.media_bridge import MediaBridge
from stridit.app.model_manager_dialog import ModelManagerDialog
from stridit.app.playback import PlaybackController
from stridit.app.queue_dialog import QueueDialog
from stridit.app.settings_dialog import SettingsDialog
from stridit.app.shortcuts_dialog import ShortcutsDialog
from stridit.app.timeline import TimelineWidget
from stridit.app.tools_panel import PipelineCard, ToolsPanel, TopCanvasBar
from stridit.app.ui.dialogs_base import show_confirm, show_warning
from stridit.app.ui.icons import build_app_icon
from stridit.app.ui.primitives import StatusPill, make_mono_font
from stridit.app.ui.theme import apply_windows_dark_titlebar
from stridit.app.ui.toasts import ToastManager
from stridit.app.viewer import ViewerWidget
from stridit.core.config import AppConfig, load_config, save_config
from stridit.core.diagnostics import collect_diagnostics_text
from stridit.core.errors import (
    MessageKey,
    format_user_message,
)
from stridit.core.hardware import (
    MIN_NVIDIA_DRIVER_STR,
    MIN_RECOMMENDED_VRAM_MB,
    HardwareReport,
    PowerSource,
    probe_hardware,
)
from stridit.core.identity import (
    APP_NAME,
    APP_TITLE,
    LEGACY_PROJECT_FILE_EXTENSION,
    PROJECT_FILE_EXTENSION,
)
from stridit.core.jobs import JobContext, JobManager, ThermalSlowdownMonitor
from stridit.core.paths import reveal_in_explorer, write_registry_storage_prefs
from stridit.core.protocol import Message
from stridit.core.supervisor import WorkerSupervisor
from stridit.core.workspace import SessionHandle, WorkspaceManager
from stridit.pipeline.batch_queue import (
    BatchJob,
    cast_alpha_mode,
    cast_batch_mode,
    cast_layer_scope,
    cast_mode,
    parse_target_obj_ids,
)
from stridit.pipeline.markers import (
    TimelineMarker,
    build_markers,
    write_markers_edl,
    write_markers_xml,
)
from stridit.pipeline.mask_edit import (
    BatchMaskEdit,
    EditTarget,
    MaskPatchEdit,
    MaskUndoStack,
)
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.project import (
    PROJECT_EXT,
    ProjectMediaRef,
    SubjectLayer,
    VmtProject,
    clear_autosave,
    default_subject_layer,
    is_project_file,
    resolve_active_obj_id,
)
from stridit.pipeline.proxy import compute_proxy_dimensions
from stridit.pipeline.segments import (
    SegmentPlan,
)

logger = logging.getLogger(__name__)


def load_app_icon() -> QIcon | None:
    """Locate bundled ``stridit.ico`` for the Qt window/dialog icon (M6B-01)."""
    candidates: list[Path] = []
    meipass: object = getattr(sys, "_MEIPASS", None)
    if isinstance(meipass, str) and meipass:
        candidates.append(Path(meipass) / "stridit.ico")
    exe_dir = Path(sys.executable).resolve().parent
    candidates.extend(
        [
            exe_dir / "_internal" / "stridit.ico",
            exe_dir / "stridit.ico",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            icon = QIcon(str(cand))
            if not icon.isNull():
                return icon
    return build_app_icon()


def apply_dark_palette(app: QApplication) -> None:
    """Apply the neutral achromatic studio dark theme."""
    from stridit.app.ui.theme import apply_theme

    apply_theme(app)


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
    _prewarm_done_sig = Signal(bool)

    open_action: QAction
    open_project_action: QAction
    save_project_action: QAction
    save_project_as_action: QAction
    close_clip_action: QAction
    export_action: QAction
    export_markers_action: QAction
    render_queue_action: QAction
    settings_action: QAction
    undo_action: QAction
    redo_action: QAction
    mask_menu: QMenu
    recent_menu: QMenu
    clear_mask_action: QAction
    invert_mask_action: QAction
    copy_prev_mask_action: QAction
    check_updates_action: QAction
    clear_range_masks_action: QAction
    fill_gaps_action: QAction
    lock_retrack_action: QAction
    refine_matte_action: QAction
    next_flagged_action: QAction
    prev_flagged_action: QAction
    next_key_action: QAction
    prev_key_action: QAction
    preview_matte_action: QAction
    add_layer_action: QAction
    rename_layer_action: QAction
    toggle_layer_vis_action: QAction
    toggle_layer_lock_action: QAction
    delete_layer_action: QAction
    zoom_fit_action: QAction
    zoom_100_action: QAction
    zoom_in_action: QAction
    zoom_out_action: QAction
    display_mode_action: QAction
    reset_layout_action: QAction
    quick_start_action: QAction
    shortcuts_action: QAction
    model_manager_action: QAction
    open_logs_action: QAction
    open_data_action: QAction
    copy_diagnostics_action: QAction
    about_action: QAction
    export_btn: QPushButton
    gpu_label: StatusPill
    top_canvas_bar: TopCanvasBar
    pipeline_card: PipelineCard
    layers_panel: LayersPanel
    tools_panel: ToolsPanel
    viewer_panel: ViewerWidget
    inspector_panel: InspectorPanel
    timeline_bar: TimelineWidget
    _splitter: QSplitter
    _shortcuts: list[QShortcut]

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        workspace: WorkspaceManager | None = None,
        supervisor: WorkerSupervisor | None = None,
        jobs: JobManager | None = None,
        hardware_report: HardwareReport | None = None,
        show_error_dialogs: bool = True,
        enable_prewarm: bool = True,
        check_models_on_startup: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        app_icon = QApplication.windowIcon()
        if app_icon.isNull():
            loaded_icon = load_app_icon()
            if loaded_icon is not None:
                self.setWindowIcon(loaded_icon)
        else:
            self.setWindowIcon(app_icon)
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
        self._enable_prewarm = enable_prewarm
        self._prewarm_cancel_event = threading.Event()
        self._prewarm_thread: threading.Thread | None = None
        self._dirty_matte_frames: set[tuple[int, int]] = set()
        self._last_matted_budget_mp: float | None = None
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
        self._display_mask_cache: OrderedDict[
            tuple[int, int, int, int], NDArray[np.uint8] | None
        ] = OrderedDict()
        self._active_obj_id: int = 1
        self._subject_layers: tuple[SubjectLayer, ...] = (default_subject_layer(1),)
        self._frame_prompts: dict[
            int, tuple[list[tuple[float, float, int]], tuple[float, float, float, float] | None]
        ] = {}
        self._frame_seed_masks: dict[int, NDArray[np.uint8]] = {}
        self._strip_states: dict[int, str] = {}
        # Per-object stashes for non-active layers (active dicts above stay int-keyed).
        self._prompts_by_obj: dict[
            int,
            dict[
                int, tuple[list[tuple[float, float, int]], tuple[float, float, float, float] | None]
            ],
        ] = {}
        self._seeds_by_obj: dict[int, dict[int, NDArray[np.uint8]]] = {}
        self._strip_by_obj: dict[int, dict[int, str]] = {}
        self._loaded_tracker_seg: tuple[int, int] | None = None
        self._last_track_preview_t: float = 0.0
        self._cached_media_ref: ProjectMediaRef | None = None
        self._track_done_event = threading.Event()
        self._track_error_msg: str | None = None
        self._track_buffer_lock = threading.Lock()
        self._track_mask_buffer: dict[
            int, dict[int, tuple[NDArray[np.uint8], Literal["ai", "locked"]]]
        ] = {}
        self._live_track_preview_mask: tuple[int, int, NDArray[np.uint8]] | None = None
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
        self._matting_loaded_engine: str | None = None
        self._flagged_frames: list[int] = []
        self._tracked_areas: dict[int, int] = {}
        self._matte_run_seq: int = 0
        self._active_matte_run_id: int | None = None
        self._cancelling_matte: bool = False
        self._last_matte_preview_t: float = 0.0
        self._matte_user_scrubbed: bool = False
        self._undo_stack = MaskUndoStack()
        self._pre_stroke_mask: NDArray[np.uint8] | None = None
        self._pre_stroke_obj_id: int = 1
        self._pre_stroke_target: EditTarget = "mask"
        self._pre_stroke_key_flag: str | None = None
        self._pre_stroke_strip_state: str | None = None
        self._pre_stroke_had_alpha: bool = False
        self._scene_cuts: list[int] = []
        self._project_path: Path | None = None
        self._project_dirty: bool = False
        self._prompt_unsaved_on_close_in_tests: bool = False
        self._dwm_applied: bool = False
        self._pending_project: VmtProject | None = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(self.config.autosave_interval_s * 1000)
        self._autosave_timer.timeout.connect(self._on_autosave_timer)
        self._autosave_timer.start()

        self.media_bridge = MediaBridge(self.supervisor, parent=self)
        self.playback = PlaybackController(parent=self)
        self.audio_player = AudioPlayer(
            parent=self,
            volume=self.config.audio_volume,
            muted=self.config.audio_muted,
        )
        self.playback.attach_audio_player(self.audio_player)

        self._thermal_monitor = ThermalSlowdownMonitor()
        self.edit_ctrl = EditController(self)
        self.track_ctrl = TrackController(self)
        self.matte_ctrl = MatteController(self)
        self.export_ctrl = ExportController(self)
        self.project_ctrl = ProjectController(self)
        self.batch_ctrl = BatchController(self)
        self._queue_dialog = QueueDialog(self, self.batch_ctrl)
        self.job_state = UiJobStateMachine(MainWindowJobUiAdapter(self))
        self._build_menus()
        self._build_body()
        self.toast_manager = ToastManager(self.viewer_panel, margin_x=12, margin_bottom=12)
        self._build_status_bar()
        self._wire_signals()
        self._wire_shortcuts()
        self.viewer_panel.empty_state.set_recent_files(self.config.recent_files)
        self._restore_workspace_layout()
        self.timeline_bar.set_audio_muted(self.config.audio_muted)
        self.timeline_bar.set_audio_volume(round(self.config.audio_volume * 100))
        self.tools_panel.set_ai_enabled(self.hardware.ai_ready, self.ai_disabled_reason)
        self._set_subject_layers(self._subject_layers, self._active_obj_id, mark_dirty=False)
        self.update_power_status(self.hardware.power_source)
        self._update_window_title()
        self.statusBar().showMessage("Open a video (Ctrl+O) or drag and drop to begin")
        if self._show_error_dialogs and check_models_on_startup:
            QTimer.singleShot(250, self._check_models_on_startup)

    def _on_supervisor_event(self, role: str, msg: Message) -> None:
        handle_supervisor_event(self, role, msg)

    def _build_menus(self) -> None:
        build_menus(self)

    def _build_body(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(6, 4, 6, 4)
        root_layout.setSpacing(4)

        # 34 px Contextual Top Canvas Bar above the horizontal QSplitter
        # (preserves T-U07 sibling geometry for tools_panel < viewer_panel < inspector_panel).
        self.top_canvas_bar = TopCanvasBar(central)
        root_layout.addWidget(self.top_canvas_bar)

        self._splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.pipeline_card = PipelineCard(central)
        self.tools_panel = ToolsPanel(
            central,
            canvas_bar=self.top_canvas_bar,
            pipeline_card=self.pipeline_card,
        )
        self.viewer_panel = ViewerWidget(central)
        self.inspector_panel = InspectorPanel(central)
        self.layers_panel = LayersPanel(self.inspector_panel)
        self.inspector_panel.attach_studio_sections(self.pipeline_card, self.layers_panel)
        self.inspector_panel.clip_meta_toggled.connect(self._on_clip_meta_toggled)

        self._splitter.addWidget(self.tools_panel)
        self._splitter.addWidget(self.viewer_panel)
        self._splitter.addWidget(self.inspector_panel)
        self._splitter.setCollapsible(0, False)
        self._splitter.setCollapsible(1, False)
        self._splitter.setCollapsible(2, False)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setStretchFactor(2, 0)
        self._splitter.setSizes([48, 932, 288])

        self.timeline_bar = TimelineWidget(central)

        root_layout.addWidget(self._splitter, stretch=1)
        root_layout.addWidget(self.timeline_bar)
        self.setCentralWidget(central)

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.jobs_label = QLabel("Ready")
        self.jobs_label.setProperty("role", "muted")
        self.export_progress_bar = QProgressBar(self)
        self.export_progress_bar.setFixedWidth(180)
        self.export_progress_bar.setVisible(False)
        self.cancel_job_btn = QPushButton("Cancel", self)
        self.cancel_job_btn.setVisible(False)
        self.cancel_job_btn.clicked.connect(self.cancel_active_job)
        self.reveal_export_btn = QPushButton("Reveal in Explorer", self)
        self.reveal_export_btn.setVisible(False)
        self.reveal_export_btn.clicked.connect(self._on_reveal_export)
        self.power_label = StatusPill("", variant="warning", show_dot=True, parent=self)
        self.power_label.setVisible(False)
        self.disk_label = QLabel(f"Disk: {self.hardware.data_root_free_gb:.1f} GB free")
        self.disk_label.setFont(make_mono_font(8))
        self.disk_label.setProperty("role", "muted")
        sb.addWidget(self.jobs_label, stretch=1)
        sb.addWidget(self.export_progress_bar)
        sb.addWidget(self.cancel_job_btn)
        sb.addWidget(self.reveal_export_btn)
        sb.addPermanentWidget(self.power_label)
        sb.addPermanentWidget(self.gpu_label)
        sb.addPermanentWidget(self.disk_label)
        self.setStatusBar(sb)

    def update_power_status(self, power_source: PowerSource | None = None) -> None:
        """Show or hide the battery-power warning in the status bar (M5-10, R-12)."""
        source = power_source if power_source is not None else self.hardware.power_source
        if source == "battery":
            self.power_label.set_pill_text("On battery — connect AC for full GPU speed")
            self.power_label.setVisible(True)
        else:
            self.power_label.set_pill_text("")
            self.power_label.setVisible(False)

    def _wire_signals(self) -> None:
        wire_signals(self)

    def _wire_shortcuts(self) -> None:
        wire_shortcuts(self)

    # -- multi-subject layer state (v0.4 Stage 3C, P6) ------------------------

    def _active_layer(self) -> SubjectLayer | None:
        for layer in self._subject_layers:
            if layer.obj_id == self._active_obj_id:
                return layer
        return None

    def _stash_active_layer_state(
        self, old_obj_id: int, new_obj_id: int, *, discard_old: bool = False
    ) -> None:
        if old_obj_id == new_obj_id:
            return
        if not discard_old:
            self._prompts_by_obj[old_obj_id] = self._frame_prompts
            self._seeds_by_obj[old_obj_id] = self._frame_seed_masks
            self._strip_by_obj[old_obj_id] = self._strip_states
        self._frame_prompts = self._prompts_by_obj.pop(new_obj_id, {})
        self._frame_seed_masks = self._seeds_by_obj.pop(new_obj_id, {})
        self._strip_states = dict(self._strip_by_obj.pop(new_obj_id, {}))
        if self._mask_store is not None:
            for frame_idx, flag in self._mask_store.list_states(obj_id=new_obj_id).items():
                self._strip_states.setdefault(frame_idx, flag)

    def _set_subject_layers(
        self,
        layers: tuple[SubjectLayer, ...],
        active_obj_id: int,
        *,
        mark_dirty: bool = True,
    ) -> None:
        """Sync panel/viewer/timeline/strip to ``layers`` + resolved active layer."""
        resolved_layers = tuple(layers) if layers else (default_subject_layer(1),)
        resolved_active = resolve_active_obj_id(resolved_layers, active_obj_id)
        old_active = self._active_obj_id
        self._stash_active_layer_state(
            old_active,
            resolved_active,
            discard_old=old_active not in {layer.obj_id for layer in resolved_layers},
        )
        self._subject_layers = resolved_layers
        self._active_obj_id = resolved_active
        if hasattr(self, "layers_panel"):
            self.layers_panel.set_layers(resolved_layers, resolved_active)
        if hasattr(self, "top_canvas_bar"):
            active_layer = self._active_layer()
            self.top_canvas_bar.set_locked_layer_notice(
                active_layer.name if (active_layer is not None and active_layer.locked) else None
            )
        self._sync_stale_matte_indicators()
        if hasattr(self, "timeline_bar"):
            active_layer = self._active_layer()
            if active_layer is not None:
                self.timeline_bar.set_active_layer(active_layer.name, active_layer.color_rgb)
            self.timeline_bar.strip.set_frame_states(self._strip_states)
        if mark_dirty and self.current_source_info is not None:
            self._project_dirty = True
        if hasattr(self, "viewer_panel"):
            if self.viewer_panel.has_frame and self.viewer_panel.current_index >= 0:
                idx = self.viewer_panel.current_index
                active_mask = self._get_mask_for_display(idx, obj_id=self._active_obj_id)
                inactive = self._collect_inactive_layer_masks(idx)
                pts, box = self._frame_prompts.get(idx, ([], None))
                self.viewer_panel.set_layer_view_state(
                    resolved_layers, resolved_active, active_mask, inactive
                )
                self.viewer_panel.set_prompts(pts, box, frame_index=idx)
            else:
                self.viewer_panel.set_subject_layers(resolved_layers, resolved_active)

    def _get_mask_for_display(self, index: int, *, obj_id: int) -> NDArray[np.uint8] | None:
        """Read-through mask lookup: refined alpha -> live track buffer -> MaskStore."""
        live = self._live_track_preview_mask
        has_live = live is not None and live[0] == obj_id and live[1] == index
        store = self._mask_store
        with self._track_buffer_lock:
            has_buffered = self._track_mask_buffer.get(obj_id, {}).get(index)
        if store is not None and not has_live and has_buffered is None:
            ckey = (id(store), store.revision, obj_id, index)
            if ckey in self._display_mask_cache:
                self._display_mask_cache.move_to_end(ckey)
                return self._display_mask_cache[ckey]
            alpha = store.get_alpha(index, obj_id=obj_id)
            result: NDArray[np.uint8] | None = (
                alpha if alpha is not None else store.get_mask(index, obj_id=obj_id)
            )
            self._display_mask_cache[ckey] = result
            self._display_mask_cache.move_to_end(ckey)
            while len(self._display_mask_cache) > 32:
                self._display_mask_cache.popitem(last=False)
            return result
        if store is not None:
            alpha = store.get_alpha(index, obj_id=obj_id)
            if alpha is not None:
                return alpha
        if has_live and live is not None:
            return live[2]
        if has_buffered is not None:
            return has_buffered[0]
        if store is not None:
            return store.get_mask(index, obj_id=obj_id)
        return None

    def _refresh_viewer_layers_current(self) -> None:
        """Push active + visible-inactive masks for the displayed frame to the viewer."""
        if not hasattr(self, "viewer_panel") or not self.viewer_panel.has_frame:
            return
        index = self.viewer_panel.current_index
        if index < 0:
            return
        active_mask = self._get_mask_for_display(index, obj_id=self._active_obj_id)
        inactive = self._collect_inactive_layer_masks(index)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_layer_view_state(
            self._subject_layers, self._active_obj_id, active_mask, inactive
        )
        self.viewer_panel.set_prompts(pts, box, frame_index=index)

    def _collect_inactive_layer_masks(self, index: int) -> dict[int, NDArray[np.uint8]]:
        """Load visible non-active layer alphas/masks for ``index``."""
        inactive: dict[int, NDArray[np.uint8]] = {}
        if self._mask_store is None:
            return inactive
        for layer in self._subject_layers:
            if not layer.visible or layer.obj_id == self._active_obj_id:
                continue
            layer_mask = self._get_mask_for_display(index, obj_id=layer.obj_id)
            if layer_mask is not None:
                inactive[layer.obj_id] = layer_mask
        return inactive

    def _on_layers_changed(self, layers_obj: object, active_obj_id: int) -> None:
        layers: tuple[SubjectLayer, ...] = layers_obj  # type: ignore[assignment]
        self._set_subject_layers(tuple(layers), int(active_obj_id))

    def _on_layer_deleted(self, obj_id: int) -> None:
        if self._mask_store is not None:
            self._mask_store.delete_object(obj_id)
        self._prompts_by_obj.pop(obj_id, None)
        self._seeds_by_obj.pop(obj_id, None)
        self._strip_by_obj.pop(obj_id, None)
        self._dirty_matte_frames = {ref for ref in self._dirty_matte_frames if ref[0] != obj_id}
        self._undo_stack.remove_obj_id(obj_id)

    def _reset_subject_layers(self) -> None:
        self._active_obj_id = 1
        self._prompts_by_obj.clear()
        self._seeds_by_obj.clear()
        self._strip_by_obj.clear()
        self._frame_prompts.clear()
        self._frame_seed_masks.clear()
        self._strip_states.clear()
        self._set_subject_layers((default_subject_layer(1),), 1, mark_dirty=False)

    def refine_all_layers(self) -> str:
        """Refine mattes for all visible, unlocked layers sequentially (Stage 3C)."""
        return self.start_matting(refine_all_layers=True)

    def _on_open_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            "",
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v *.mts *.m2ts);;All Files (*)",
        )
        if selected:
            p = Path(selected)
            if is_project_file(p):
                self.load_project_file_async(p)
            else:
                self.open_video(p)

    def _on_open_project_dialog(self) -> None:
        filt = (
            f"{APP_NAME} Projects (*{PROJECT_FILE_EXTENSION} *{LEGACY_PROJECT_FILE_EXTENSION});;"
            "All Files (*)"
        )
        selected, _ = QFileDialog.getOpenFileName(
            self,
            f"Open {APP_NAME} Project",
            "",
            filt,
        )
        if selected:
            self.load_project_file_async(Path(selected))

    def _on_timeline_context_menu(self, global_pos_obj: object) -> None:
        if self.current_source_info is None:
            return
        pos: QPoint = global_pos_obj  # type: ignore[assignment]
        menu = QMenu(self)
        menu.addAction(self.clear_mask_action)
        menu.addAction(self.invert_mask_action)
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

    def check_for_updates_dialog(self) -> None:
        """Strictly manual, user-triggered release check (zero background polling)."""
        import threading

        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from stridit.app.ui.dialogs_base import _MessageDialog
        from stridit.app.ui.tokens import SEMANTIC_INFO, SEMANTIC_SUCCESS, SEMANTIC_WARNING
        from stridit.core.updates import UpdateCheckResult, check_for_updates

        self.statusBar().showMessage("Checking for updates...", 3000)
        holder: list[UpdateCheckResult] = []

        def _worker() -> None:
            holder.append(check_for_updates())

        t = threading.Thread(target=_worker, name="update-check", daemon=True)
        t.start()

        def _poll() -> None:
            if t.is_alive():
                QTimer.singleShot(80, _poll)
                return
            res = holder[0] if holder else None
            if res is None or res.status == "error":
                msg = (
                    res.error_message
                    if res is not None and res.error_message
                    else "Could not check for updates right now."
                )
                dlg = _MessageDialog(
                    self,
                    title="Update Check Unavailable",
                    message=msg,
                    icon_name="alert-triangle",
                    icon_color=SEMANTIC_WARNING,
                    confirm_text="OK",
                )
                dlg.exec()
                return
            if res.status == "update_available":
                url = res.release_url
                dlg = _MessageDialog(
                    self,
                    title="Update Available",
                    message=(
                        f"{APP_NAME} v{res.latest_version} is available "
                        f"(you are running v{res.current_version})."
                    ),
                    icon_name="sparkles",
                    icon_color=SEMANTIC_INFO,
                    confirm_text="Close",
                    extra_buttons=[
                        (
                            "Open Releases Page",
                            lambda: QDesktopServices.openUrl(QUrl(url)),
                        )
                    ],
                )
                dlg.exec()
                return
            dlg = _MessageDialog(
                self,
                title="You're Up to Date",
                message=f"You are running the latest version ({APP_NAME} v{res.current_version}).",
                icon_name="check-circle",
                icon_color=SEMANTIC_SUCCESS,
                confirm_text="OK",
            )
            dlg.exec()

        QTimer.singleShot(80, _poll)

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
            new_data_dir = dlg.result_data_dir()
            if new_data_dir is not None:
                write_registry_storage_prefs(
                    data_dir=new_data_dir,
                    default_export_dir=new_cfg.default_export_dir,
                )
            save_config(new_cfg)
            self.config = new_cfg
            self.tools_panel.set_matting_budget_mp(self.config.matting_budget_mp)
            self._autosave_timer.setInterval(self.config.autosave_interval_s * 1000)
            self.statusBar().showMessage("Settings saved.", 4000)

    def show_model_manager_dialog(self, *, verify_on_open: bool = True) -> None:
        """Open the offline Model Weights dialog (M6A-02, FR-Y01)."""
        dlg = ModelManagerDialog(
            config=self.config,
            verify_on_open=verify_on_open,
            parent=self,
        )
        dlg.exec()
        self._refresh_disk_free_label()

    def _refresh_disk_free_label(self) -> None:
        if not hasattr(self, "disk_label"):
            return
        try:
            import shutil

            free_gb = shutil.disk_usage(self.workspace.data_root).free / (1024**3)
            self.disk_label.setText(f"Disk: {free_gb:.1f} GB free")
        except OSError:
            pass

    def show_quick_start_dialog(self) -> None:
        """Open the in-app Quick Start Guide & VFX glossary."""
        from stridit.app.quick_start_dialog import QuickStartDialog

        dlg = QuickStartDialog(parent=self)
        dlg.exec()

    def open_logs_folder(self) -> None:
        """Open the logs directory in Windows Explorer."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from stridit.core.paths import get_logs_dir

        logs_dir = get_logs_dir()
        logs_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(logs_dir)))

    def open_data_folder(self) -> None:
        """Open the App Data directory in Windows Explorer."""
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        data_root = self.workspace.data_root
        data_root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(data_root)))

    def _update_undo_redo_actions(self) -> None:
        if hasattr(self, "undo_action"):
            self.undo_action.setEnabled(self._undo_stack.can_undo)
        if hasattr(self, "redo_action"):
            self.redo_action.setEnabled(self._undo_stack.can_redo)

    def _check_models_on_startup(self) -> None:
        """Offer the Model Weights dialog on startup if any weight file is missing."""
        if self._cleaned_up or not self._show_error_dialogs:
            return
        from stridit.core.models import inspect_all_models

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
            logger.exception("Failed to create workspace session for %s: %s", path.name, exc)
            msg = (
                "Could not create a temporary workspace session. "
                "Check that your App Data folder is writable and has free disk space."
            )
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
        raw_path = info.get("path")
        if isinstance(raw_path, str) and raw_path:
            self.audio_player.load_source(raw_path)
        else:
            self.audio_player.unload()
        self.inspector_panel.set_source_info(info)
        self.close_clip_action.setEnabled(True)
        self.export_action.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.export_btn.setToolTip("Export matte or composite (Ctrl+E)")
        self.export_markers_action.setEnabled(True)
        self.save_project_action.setEnabled(True)
        self.save_project_as_action.setEnabled(True)
        self.jobs_label.setText("Ready")
        self.statusBar().showMessage("Click your subject to add a prompt, then press T to track")
        self._refresh_disk_free_label()

        self._frame_prompts.clear()
        self._frame_seed_masks.clear()
        self._strip_states.clear()
        self._scene_cuts.clear()
        self._flagged_frames.clear()
        self._tracked_areas.clear()
        self._dirty_matte_frames.clear()
        self._last_matted_budget_mp = None
        self._live_track_preview_mask = None
        self.reveal_export_btn.setVisible(False)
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
        self._reset_subject_layers()
        self.tools_panel.set_clip_loaded(frame_count > 0)
        self.inspector_panel.set_clip_loaded(frame_count > 0)
        self.viewer_panel.set_show_unmasked_hint(frame_count > 0)
        self.tools_panel.set_matting_budget_mp(self.config.matting_budget_mp)
        self.timeline_bar.set_has_audio(bool(info.get("audio")))
        self._on_tool_selected("point")
        path_str = str(info.get("path", ""))
        if path_str:
            self._record_recent_file(path_str)
        self._sync_stale_matte_indicators()
        self._update_window_title()

        if self._pending_project is not None:
            proj = self._pending_project
            self._pending_project = None
            self._apply_project_data(proj)

        if frame_count > 0:
            self.media_bridge.request_frame(0)
            if self._active_session is not None and self._enable_prewarm and self.hardware.ai_ready:
                opened_session = self._active_session
                QTimer.singleShot(
                    150,
                    lambda s=opened_session: self.track_ctrl.start_prewarm(s),
                )

    def _on_clip_open_failed(self, title: str, message: str) -> None:
        self._close_active_session()
        self.jobs_label.setText("Ready")
        self._show_error(title, message)

    def _on_worker_crashed(self, message: str) -> None:
        self.playback.pause()
        self.jobs_label.setText("Ready")
        self._show_error("Worker Stopped", message)

    def _show_error(self, title: str, message: str) -> None:
        self.last_error_message = message
        logger.warning("%s: %s", title, message)
        if self._show_error_dialogs and not self._error_dialog_open:
            self._error_dialog_open = True
            try:
                is_model_err = "model file is missing" in message.lower() or (
                    "download it again" in message.lower()
                )
                if is_model_err:
                    from stridit.app.ui.dialogs_base import _MessageDialog

                    dlg = _MessageDialog(
                        self,
                        title=title,
                        message=message,
                        icon_name="alert-triangle",
                        icon_color="#E0B15A",
                        confirm_text="OK",
                        extra_buttons=[
                            (
                                "Open Model Manager",
                                lambda: self.show_model_manager_dialog(verify_on_open=False),
                            )
                        ],
                    )
                    dlg.exec()
                else:
                    show_warning(self, title, message)
            finally:
                self._error_dialog_open = False

    def _on_status_msg_ui(self, text: str) -> None:
        self.jobs_label.setText(text)

    def _on_prompt_failed_ui(self, message: str) -> None:
        self.last_error_message = message
        logger.warning("Prompt Failed: %s", message)
        self.jobs_label.setText(f"Prompt error — {message}")

    def _on_timeline_scrub(self, index: int) -> None:
        if self._active_matte_run_id is not None:
            self._matte_user_scrubbed = True
        self.playback.pause()
        self.playback.set_current_frame(index, emit=False)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_prompts(pts, box, frame_index=index)
        self.media_bridge.request_frame(index)

    def _persist_audio_config(self) -> None:
        try:
            save_config(self.config)
        except OSError:
            logger.exception("Failed to persist audio settings")

    def _schedule_audio_config_persist(self) -> None:
        timer = getattr(self, "_audio_cfg_timer", None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.setInterval(400)
            timer.timeout.connect(self._flush_audio_config)
            self._audio_cfg_timer = timer
        self._audio_cfg_dirty = True
        timer.start()

    def _flush_audio_config(self) -> None:
        timer = getattr(self, "_audio_cfg_timer", None)
        if timer is not None and timer.isActive():
            timer.stop()
        if getattr(self, "_audio_cfg_dirty", False):
            self._audio_cfg_dirty = False
            self._persist_audio_config()

    def _on_audio_mute_toggled(self, muted: bool) -> None:
        self.config = replace(self.config, audio_muted=bool(muted))
        self._persist_audio_config()
        self.audio_player.set_muted(bool(muted))
        self.timeline_bar.set_audio_muted(bool(muted))
        if not muted and self.playback.is_playing and self.playback.playback_rate == 1.0:
            self.audio_player.play(self.playback.current_frame / self.playback.fps)

    def toggle_audio_mute(self) -> None:
        self._on_audio_mute_toggled(not self.config.audio_muted)

    def _on_audio_volume_changed(self, value: int) -> None:
        volume = max(0.0, min(1.0, value / 100.0))
        self.config = replace(self.config, audio_volume=volume)
        self._schedule_audio_config_persist()
        self.audio_player.set_volume(volume)

    def _on_playback_frame_requested(self, index: int) -> None:
        self.timeline_bar.set_current_frame(index)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_prompts(pts, box, frame_index=index)
        self.media_bridge.request_frame(index)

    def _on_frame_ready(self, index: int, image: QImage, latency_ms: float) -> None:
        self.last_frame_latency_ms = latency_ms
        mask_u8 = self._get_mask_for_display(index, obj_id=self._active_obj_id)
        inactive_masks = self._collect_inactive_layer_masks(index)
        pts, box = self._frame_prompts.get(index, ([], None))
        self.viewer_panel.set_frame(index, image, mask_u8=mask_u8, inactive_masks=inactive_masks)
        self.viewer_panel.set_prompts(pts, box, frame_index=index)

    def _on_reveal_export(self) -> None:
        if self.last_export_path is None:
            return
        reveal_in_explorer(self.last_export_path)

    def jump_next_flagged_frame(self) -> int | None:
        """Jump playhead to the next >20% area-jump flagged frame (T-Q02, v0.2-C)."""
        if not self._flagged_frames:
            self.statusBar().showMessage("No flagged flicker frames in this clip.", 3500)
            return None
        cur = self.playback.current_frame
        nxt = next((f for f in self._flagged_frames if f > cur), self._flagged_frames[0])
        pos = self._flagged_frames.index(nxt) + 1
        self._on_timeline_scrub(nxt)
        self.timeline_bar.set_current_frame(nxt)
        self.statusBar().showMessage(
            f"Flagged flicker frame {nxt} ({pos}/{len(self._flagged_frames)})",
            3000,
        )
        return nxt

    def jump_prev_flagged_frame(self) -> int | None:
        """Jump playhead to the previous >20% area-jump flagged frame (T-Q02, v0.2-C)."""
        if not self._flagged_frames:
            self.statusBar().showMessage("No flagged flicker frames in this clip.", 3500)
            return None
        cur = self.playback.current_frame
        prev = next(
            (f for f in reversed(self._flagged_frames) if f < cur),
            self._flagged_frames[-1],
        )
        pos = self._flagged_frames.index(prev) + 1
        self._on_timeline_scrub(prev)
        self.timeline_bar.set_current_frame(prev)
        self.statusBar().showMessage(
            f"Flagged flicker frame {prev} ({pos}/{len(self._flagged_frames)})",
            3000,
        )
        return prev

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
        self.project_ctrl.cancel_and_drain(timeout=2.0)
        self.project_ctrl.invalidate_mask_cache()
        self.track_ctrl.cancel_prewarm(wait_timeout=1.5)
        self.playback.reset()
        self.audio_player.unload()
        self.timeline_bar.reset()
        self.viewer_panel.clear()
        self.inspector_panel.clear()
        self.media_bridge.close_clip()
        if self.supervisor.is_running("gpu"):
            with contextlib.suppress(Exception):
                self.supervisor.send_command("gpu", "track.close_segment", {})
        self.current_source_info = None
        self._mask_store = None
        with self._track_buffer_lock:
            self._track_mask_buffer.clear()
        self._live_track_preview_mask = None
        self._frame_prompts.clear()
        self._frame_seed_masks.clear()
        self._strip_states.clear()
        self._scene_cuts.clear()
        self._flagged_frames.clear()
        self._tracked_areas.clear()
        self._dirty_matte_frames.clear()
        self._last_matted_budget_mp = None
        self._live_track_preview_mask = None
        self.reveal_export_btn.setVisible(False)
        self._undo_stack.clear()
        self._reset_subject_layers()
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
        self.export_btn.setEnabled(False)
        self.export_markers_action.setEnabled(False)
        self.save_project_action.setEnabled(False)
        self.save_project_as_action.setEnabled(False)
        self.tools_panel.set_clip_loaded(False)
        self.tools_panel.set_tracking_active(False)
        self.tools_panel.set_matting_active(False)
        self._close_active_session()

    def _on_tool_selected(self, mode_str: str) -> None:
        return self.edit_ctrl._on_tool_selected(mode_str)

    def _on_point_prompted(self, px: float, py: float, label: int) -> None:
        return self.edit_ctrl._on_point_prompted(px, py, label)

    def _on_prompt_stroke_finished(self, sampled_obj: object, label: int) -> None:
        return self.edit_ctrl._on_prompt_stroke_finished(sampled_obj, label)

    def _on_box_prompted(self, x0: float, y0: float, x1: float, y1: float) -> None:
        return self.edit_ctrl._on_box_prompted(x0, y0, x1, y1)

    def _on_brush_stroke_started(self) -> None:
        return self.edit_ctrl._on_brush_stroke_started()

    def _on_brush_stroke_finished(self, edited_obj: object, roi_obj: object) -> None:
        return self.edit_ctrl._on_brush_stroke_finished(edited_obj, roi_obj)

    def _apply_prompt_state(
        self,
        idx: int,
        pts: list[tuple[float, float, int]],
        box: tuple[float, float, float, float] | None,
        *,
        obj_id: int | None = None,
    ) -> None:
        return self.edit_ctrl._apply_prompt_state(idx, pts, box, obj_id=obj_id)

    def _apply_patch_record(
        self, rec: MaskPatchEdit, *, reverse: bool
    ) -> tuple[bool, NDArray[np.uint8] | None]:
        return self.edit_ctrl._apply_patch_record(rec, reverse=reverse)

    def _apply_batch_edit(self, rec: BatchMaskEdit, *, reverse: bool) -> None:
        return self.edit_ctrl._apply_batch_edit(rec, reverse=reverse)

    def undo_edit(self) -> bool:
        return self.edit_ctrl.undo_edit()

    def redo_edit(self) -> bool:
        return self.edit_ctrl.redo_edit()

    def _active_range_bounds(self) -> tuple[int, int]:
        return self.edit_ctrl._active_range_bounds()

    def clear_frame_mask(self, frame_idx: int | None = None) -> bool:
        return self.edit_ctrl.clear_frame_mask(frame_idx)

    def invert_frame_mask(self, frame_idx: int | None = None) -> bool:
        return self.edit_ctrl.invert_frame_mask(frame_idx)

    def copy_mask_from_neighbor(self, delta: int = -1) -> bool:
        return self.edit_ctrl.copy_mask_from_neighbor(delta)

    def clear_masks_in_range(self, *, confirm_full: bool = False) -> int:
        return self.edit_ctrl.clear_masks_in_range(confirm_full=confirm_full)

    def fill_mask_gaps_in_range(self) -> int:
        return self.edit_ctrl.fill_mask_gaps_in_range()

    def undo_prompt(self) -> None:
        return self.edit_ctrl.undo_prompt()

    def clear_frame_prompts(self) -> None:
        return self.edit_ctrl.clear_frame_prompts()

    def _ensure_tracker_loaded(self, session: SessionHandle) -> None:
        return self.track_ctrl._ensure_tracker_loaded(session)

    def _force_stop_matting_worker(self) -> None:
        return self.matte_ctrl._force_stop_matting_worker()

    def _ensure_matting_loaded(self, budget_mp: float, *, ctx: JobContext | None = None) -> None:
        return self.matte_ctrl._ensure_matting_loaded(budget_mp, ctx=ctx)

    def _on_matting_quality_changed(self, budget_mp: float) -> None:
        return self.matte_ctrl._on_matting_quality_changed(budget_mp)

    def _run_prompt_async(self, frame_idx: int) -> None:
        return self.track_ctrl._run_prompt_async(frame_idx)

    def lock_and_retrack_span(self) -> str:
        return self.track_ctrl.lock_and_retrack_span()

    def start_tracking(
        self, mode: Literal["smart", "forward", "backward", "range", "full", "span"] = "smart"
    ) -> str:
        return self.track_ctrl.start_tracking(mode)

    def _launch_tracking_job(
        self,
        job_name: str,
        steps: list[tuple[SegmentPlan, int, tuple[int, int]]],
        total_display_frames: int,
        *,
        active_obj_id: int = 1,
    ) -> str:
        return self.track_ctrl._launch_tracking_job(
            job_name, steps, total_display_frames, active_obj_id=active_obj_id
        )

    def _on_prompt_mask_ui(self, frame_idx: int, mask_obj: object) -> None:
        return self.track_ctrl._on_prompt_mask_ui(frame_idx, mask_obj)

    def _on_track_mask_ui(
        self, run_id: int, frame_idx: int, mask_obj: object, area_px: int
    ) -> None:
        return self.track_ctrl._on_track_mask_ui(run_id, frame_idx, mask_obj, area_px)

    def _on_track_progress_ui(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        return self.track_ctrl._on_track_progress_ui(run_id, done, total, eta_text)

    def _on_track_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        return self.track_ctrl._on_track_done_ui(run_id, _count, cancelled)

    def _on_track_failed_ui(self, run_id: int, title: str, message: str) -> None:
        return self.track_ctrl._on_track_failed_ui(run_id, title, message)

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
        on_finalized_frame: Callable[[int, NDArray[np.uint8]], None] | None = None,
        chunk_local_dirty: bool = False,
        obj_id: int = 1,
    ) -> tuple[int, bool]:
        return self.matte_ctrl._run_matting_range_blocking(
            ctx,
            session,
            store,
            start_f,
            end_f,
            full_w,
            full_h,
            budget_mp,
            run_id=run_id,
            on_finalized_frame=on_finalized_frame,
            chunk_local_dirty=chunk_local_dirty,
            obj_id=obj_id,
        )

    def preview_matte_24f(
        self, *, count: int = 24, budget_mp: float | None = None, obj_id: int | None = None
    ) -> str:
        return self.matte_ctrl.preview_matte_24f(count=count, budget_mp=budget_mp, obj_id=obj_id)

    def start_matting(
        self,
        start_frame: int | None = None,
        end_frame: int | None = None,
        *,
        budget_mp: float | None = None,
        obj_id: int | None = None,
        refine_all_layers: bool = False,
    ) -> str:
        return self.matte_ctrl.start_matting(
            start_frame,
            end_frame,
            budget_mp=budget_mp,
            obj_id=obj_id,
            refine_all_layers=refine_all_layers,
        )

    def _on_matte_frame_ui(self, run_id: int, frame_idx: int, alpha_obj: object) -> None:
        return self.matte_ctrl._on_matte_frame_ui(run_id, frame_idx, alpha_obj)

    def _on_matte_progress_ui(self, run_id: int, done: int, total: int, eta_text: str) -> None:
        return self.matte_ctrl._on_matte_progress_ui(run_id, done, total, eta_text)

    def _on_matte_done_ui(self, run_id: int, _count: int, cancelled: bool) -> None:
        return self.matte_ctrl._on_matte_done_ui(run_id, _count, cancelled)

    def _on_matte_failed_ui(self, run_id: int, title: str, message: str) -> None:
        return self.matte_ctrl._on_matte_failed_ui(run_id, title, message)

    def _on_export_dialog(self) -> None:
        return self.export_ctrl._on_export_dialog()

    def _collect_timeline_markers(self) -> list[TimelineMarker]:
        """Collect scene cuts, flicker flags, and locked keyframes (P12)."""
        locked: list[int] = []
        if self._mask_store is not None:
            locked = [
                frame
                for frame, state in sorted(
                    self._mask_store.list_states(obj_id=self._active_obj_id).items()
                )
                if state == "locked"
            ]
        return build_markers(
            scene_cuts=self._scene_cuts,
            flicker_frames=self._flagged_frames,
            locked_frames=locked,
        )

    def _on_export_markers_dialog(self) -> None:
        if self.current_source_info is None:
            self.statusBar().showMessage("Open a clip before exporting markers.", 3500)
            return
        dialog = MarkerExportDialog(self._collect_timeline_markers(), parent=self)
        if dialog.exec() != MarkerExportDialog.DialogCode.Accepted:
            return
        selected = dialog.selected_markers()
        if not selected:
            self.statusBar().showMessage("No markers selected to export.", 3500)
            return
        export_format = dialog.selected_format()
        src_path = Path(str(self.current_source_info.get("path", "source")))
        suffix = ".xml" if export_format == "xml" else ".edl"
        filter_text = (
            "Resolve/FCP XML (*.xml)" if export_format == "xml" else "CMX 3600 EDL (*.edl)"
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Markers",
            str(src_path.parent / f"{src_path.stem}_markers{suffix}"),
            filter_text,
        )
        if not chosen:
            return
        dest = Path(chosen)
        if dest.suffix.lower() != suffix:
            dest = dest.with_suffix(suffix)
        fps = _parse_fps(self.current_source_info)
        raw_tc = self.current_source_info.get("timecode")
        start_tc = raw_tc if isinstance(raw_tc, str) else None
        try:
            if export_format == "xml":
                write_markers_xml(dest, selected, fps, start_tc)
            else:
                write_markers_edl(dest, selected, fps, start_tc)
        except (OSError, ValueError):
            logger.exception("Marker export failed for %s", dest)
            self.statusBar().showMessage(f"Marker export failed: {dest}", 5000)
            return
        self.statusBar().showMessage(f"Exported {len(selected)} marker(s) to {dest}", 5000)

    def _show_render_queue(self) -> None:
        self._queue_dialog.show()
        self._queue_dialog.raise_()
        self._queue_dialog.activateWindow()

    def _add_to_batch_queue(self, params: dict[str, Any]) -> bool:
        project_path = str(params.get("project_path") or "")
        if not project_path or not Path(project_path).is_file():
            return False
        job = BatchJob(
            project_path=project_path,
            label=str(params.get("label") or Path(project_path).stem),
            preset_id=str(params.get("preset_id") or self.config.matte_preset_default),
            output_dir=str(params.get("output_dir") or ""),
            alpha_mode=cast_alpha_mode(params.get("alpha_mode")),
            defringe_enabled=bool(params.get("defringe_enabled", False)),
            mode=cast_mode(params.get("export_mode")),
            batch_mode=cast_batch_mode(params.get("mode")),
            layer_scope=cast_layer_scope(params.get("layer_scope")),
            target_obj_ids=parse_target_obj_ids(params.get("target_obj_ids")),
        )
        try:
            self.batch_ctrl.add_job(job)
        except ValueError:
            return False
        return True

    def start_export(
        self,
        request: ExportRequest,
        *,
        frame_provider: Callable[[int, int, int, str], bytes] | None = None,
    ) -> str:
        return self.export_ctrl.start_export(request, frame_provider=frame_provider)

    def cancel_active_job(self) -> None:
        return self.export_ctrl.cancel_active_job()

    def _on_export_progress_ui(self, done: int, total: int, eta_text: str) -> None:
        return self.export_ctrl._on_export_progress_ui(done, total, eta_text)

    def _reset_export_bar(self) -> None:
        return self.export_ctrl._reset_export_bar()

    def _on_export_done_ui(self, final_path_str: str) -> None:
        self.export_ctrl._on_export_done_ui(final_path_str)
        self.reveal_export_btn.setVisible(False)
        self.toast_manager.show_toast(
            f"Export complete — {Path(final_path_str).name}",
            severity="success",
            action_text="Reveal in Explorer",
            on_action=self._on_reveal_export,
            duration_ms=6000,
        )
        self._refresh_disk_free_label()

    def _on_export_cancelled_ui(self) -> None:
        return self.export_ctrl._on_export_cancelled_ui()

    def _on_export_failed_ui(self, title: str, message: str) -> None:
        return self.export_ctrl._on_export_failed_ui(title, message)

    def _close_active_session(self) -> None:
        if self._active_session is not None:
            self._active_session.close(keep_session_for_resume=self.config.keep_session_for_resume)
            self._active_session = None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    self.viewer_panel.set_drop_overlay_active(True)
                    event.acceptProposedAction()
                    return
        super().dragEnterEvent(event)

    def build_project(self) -> VmtProject:
        return self.project_ctrl.build_project()

    def save_project_file(self, path: Path) -> Path:
        return self.project_ctrl.save_project_file(path)

    def _apply_project_data(self, proj: VmtProject) -> None:
        return self.project_ctrl._apply_project_data(proj)

    def _finish_load_project(
        self,
        proj: VmtProject,
        path: Path,
        *,
        relink_resolver: Callable[[VmtProject], Path | None] | None = None,
    ) -> bool:
        return self.project_ctrl._finish_load_project(proj, path, relink_resolver=relink_resolver)

    def load_project_file(
        self, path: Path, *, relink_resolver: Callable[[VmtProject], Path | None] | None = None
    ) -> bool:
        return self.project_ctrl.load_project_file(path, relink_resolver=relink_resolver)

    def load_project_file_async(self, path: Path) -> None:
        return self.project_ctrl.load_project_file_async(path)

    def _on_project_loaded_ui(self, proj_obj: object, path_str: str) -> None:
        return self.project_ctrl._on_project_loaded_ui(proj_obj, path_str)

    def _on_project_load_failed_ui(self, title: str, message: str) -> None:
        return self.project_ctrl._on_project_load_failed_ui(title, message)

    def write_autosave(self) -> Path | None:
        return self.project_ctrl.write_autosave()

    def _on_autosave_timer(self) -> None:
        return self.project_ctrl._on_autosave_timer()

    def has_recoverable_autosave(self) -> bool:
        return self.project_ctrl.has_recoverable_autosave()

    def recover_autosave(
        self, *, relink_resolver: Callable[[VmtProject], Path | None] | None = None
    ) -> bool:
        return self.project_ctrl.recover_autosave(relink_resolver=relink_resolver)

    def showEvent(self, event: QShowEvent) -> None:
        self._dwm_applied = True
        apply_windows_dark_titlebar(self)
        super().showEvent(event)
        self.inspector_panel.apply_responsive_collapse(self.height())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.inspector_panel.apply_responsive_collapse(self.height())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self.viewer_panel.set_peek_original(True)
            self.top_canvas_bar.set_display_mode("source")
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Backslash and not event.isAutoRepeat():
            self.viewer_panel.set_peek_original(False)
            self.top_canvas_bar.set_display_mode(self.viewer_panel.display_mode)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def dragLeaveEvent(self, event: QDragLeaveEvent) -> None:
        self.viewer_panel.set_drop_overlay_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        self.viewer_panel.set_drop_overlay_active(False)
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if is_project_file(p):
                        self.load_project_file_async(p)
                    else:
                        self.open_video(p)
                    event.acceptProposedAction()
                    return
        super().dropEvent(event)

    def _update_window_title(self) -> None:
        name = ""
        if self._project_path is not None:
            name = self._project_path.name
        elif self.current_source_info is not None:
            p = str(self.current_source_info.get("path", ""))
            if p:
                name = Path(p).name
        if name:
            dirty_mark = " *" if self._project_dirty else ""
            self.setWindowTitle(f"{name}{dirty_mark} — {APP_NAME}")
        else:
            self.setWindowTitle(APP_TITLE)

    def _record_recent_file(self, path_str: str) -> None:
        cleaned = str(Path(path_str))
        existing = [p for p in self.config.recent_files if p != cleaned]
        updated = tuple([cleaned, *existing][:8])
        if updated != self.config.recent_files:
            self.config = replace(self.config, recent_files=updated)
            with contextlib.suppress(Exception):
                save_config(self.config)
            self._rebuild_recent_menu()
            if hasattr(self, "viewer_panel"):
                self.viewer_panel.empty_state.set_recent_files(updated)

    def _rebuild_recent_menu(self) -> None:
        if not hasattr(self, "recent_menu"):
            return
        self.recent_menu.clear()
        existing = [p for p in self.config.recent_files if p][:8]
        if not existing:
            empty_act = QAction("No Recent Files", self)
            empty_act.setEnabled(False)
            self.recent_menu.addAction(empty_act)
            return
        for path_str in existing:
            act = QAction(Path(path_str).name, self)
            act.setToolTip(path_str)
            act.triggered.connect(lambda _c=False, p=path_str: self._on_open_recent_file(p))
            self.recent_menu.addAction(act)

    def _on_open_recent_file(self, path_str: str) -> None:
        p = Path(path_str)
        if not p.is_file():
            self.toast_manager.show_toast(f"File not found: {p.name}", severity="warning")
            return
        if is_project_file(p):
            self.load_project_file_async(p)
        else:
            self.open_video(p)

    def _on_edit_blocked(self, message: str) -> None:
        self.statusBar().showMessage(message, 4000)
        self.toast_manager.show_toast(message, severity="warning", duration_ms=2400)

    def _sync_stale_matte_indicators(self) -> None:
        counts: dict[int, int] = {}
        active_dirty_frames: set[int] = set()
        for oid, frame_idx in self._dirty_matte_frames:
            counts[oid] = counts.get(oid, 0) + 1
            if oid == self._active_obj_id:
                active_dirty_frames.add(frame_idx)
        if hasattr(self, "layers_panel"):
            self.layers_panel.set_stale_layers(counts)
        if hasattr(self, "tools_panel"):
            self.tools_panel.set_stale_matte_count(counts.get(self._active_obj_id, 0))
        if hasattr(self, "timeline_bar"):
            self.timeline_bar.strip.set_dirty_matte_frames(active_dirty_frames)

    def toggle_active_layer_visibility(self) -> None:
        layer = self._active_layer()
        if layer is not None:
            self.layers_panel.set_layer_visible(layer.obj_id, not layer.visible)

    def toggle_active_layer_lock(self) -> None:
        layer = self._active_layer()
        if layer is not None:
            self.layers_panel.set_layer_locked(layer.obj_id, not layer.locked)

    def jump_next_locked_key(self) -> None:
        if self._mask_store is None:
            return
        states = (
            self._strip_states
            if self._strip_states
            else self._mask_store.list_states(obj_id=self._active_obj_id)
        )
        locked = sorted(f for f, state in states.items() if state == "locked")
        if not locked:
            self.toast_manager.show_toast("No locked keyframes on active layer.", severity="info")
            return
        cur = self.playback.current_frame
        nxt = next((f for f in locked if f > cur), locked[0])
        self.timeline_bar.set_current_frame(nxt)
        self._on_timeline_scrub(nxt)

    def jump_prev_locked_key(self) -> None:
        if self._mask_store is None:
            return
        states = (
            self._strip_states
            if self._strip_states
            else self._mask_store.list_states(obj_id=self._active_obj_id)
        )
        locked = sorted(f for f, state in states.items() if state == "locked")
        if not locked:
            self.toast_manager.show_toast("No locked keyframes on active layer.", severity="info")
            return
        cur = self.playback.current_frame
        prv = next((f for f in reversed(locked) if f < cur), locked[-1])
        self.timeline_bar.set_current_frame(prv)
        self._on_timeline_scrub(prv)

    def _on_clip_meta_toggled(self, collapsed: bool) -> None:
        self.config = replace(self.config, clip_meta_collapsed=collapsed)

    def _restore_workspace_layout(self) -> None:
        if len(self.config.workspace_splitter_sizes) == 3 and all(
            s > 0 for s in self.config.workspace_splitter_sizes
        ):
            self._splitter.setSizes(list(self.config.workspace_splitter_sizes))
        if self.config.clip_meta_collapsed is not None:
            self.inspector_panel.set_clip_meta_collapsed(
                self.config.clip_meta_collapsed, user_initiated=True
            )

    def reset_workspace_layout(self) -> None:
        """Restore default splitter proportions and responsive inspector collapse."""
        self._splitter.setSizes([48, 932, 288])
        self.inspector_panel._user_toggled_meta = False
        self.inspector_panel.apply_responsive_collapse(self.height())
        self.config = replace(
            self.config,
            workspace_splitter_sizes=(),
            clip_meta_collapsed=None,
        )
        with contextlib.suppress(Exception):
            save_config(self.config)
        self.toast_manager.show_toast("Workspace layout reset.", severity="info", duration_ms=2000)

    def _should_prompt_unsaved_on_close(self) -> bool:
        if not self._project_dirty:
            return False
        if self._prompt_unsaved_on_close_in_tests:
            return True
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            return False
        return not bool(os.environ.get("PYTEST_CURRENT_TEST"))

    def update_config(self, new_config: AppConfig) -> None:
        """Replace in-memory config and persist immediately."""
        self.config = new_config
        save_config(self.config)

    def shutdown_services(self) -> None:
        """Persist settings, cancel jobs, stop workers, and close active session."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        if hasattr(self, "_splitter"):
            sizes = tuple(int(s) for s in self._splitter.sizes())
            if len(sizes) == 3 and all(s > 0 for s in sizes):
                self.config = replace(self.config, workspace_splitter_sizes=sizes)
        self.track_ctrl.cancel_prewarm(wait_timeout=1.5)
        self._autosave_timer.stop()
        self.project_ctrl.cancel_and_drain(timeout=2.0)
        self._flush_audio_config()
        clear_autosave(self.workspace.data_root)
        self._tracker_loaded = False
        self._matting_loaded = False
        self._loaded_tracker_seg = None
        self.playback.reset()
        self.audio_player.shutdown()
        self.media_bridge.close_clip()
        try:
            save_config(self.config)
        except Exception:
            logger.exception("Failed to persist config on exit")
        self.batch_ctrl.shutdown()
        self.jobs.shutdown()
        self.supervisor.shutdown_all()
        self._mask_store = None
        self._close_active_session()
        if not self.config.keep_session_for_resume:
            with contextlib.suppress(OSError):
                self.workspace.sweep_orphans()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._should_prompt_unsaved_on_close():
            discard = show_confirm(
                self,
                "Unsaved Changes",
                "You have unsaved project changes. Close without saving?",
                confirm_text="Discard & Close",
                cancel_text="Cancel",
                danger=True,
            )
            if not discard:
                event.ignore()
                return
        self.shutdown_services()
        super().closeEvent(event)
