"""Menu bar, signal wiring, and shortcut setup extracted from MainWindow (v0.2-A)."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import (
    QAction,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from stridit.app.ui.icons import make_icon
from stridit.app.ui.primitives import StatusPill
from stridit.app.ui.shortcuts import guard_single_key
from stridit.core.identity import APP_NAME
from stridit.core.ipc_schemas import parse_obj_id
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, read_shm_frame

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from stridit.app.main_window import MainWindow


def build_menus(win: MainWindow) -> None:
    mb = win.menuBar()
    file_menu = mb.addMenu("&File")

    win.open_action = QAction("&Open Video...", win)
    win.open_action.setShortcut(QKeySequence("Ctrl+O"))
    win.open_action.triggered.connect(win._on_open_dialog)
    file_menu.addAction(win.open_action)

    win.open_project_action = QAction("Open &Project...", win)
    win.open_project_action.setShortcut(QKeySequence("Ctrl+Shift+O"))
    win.open_project_action.triggered.connect(win._on_open_project_dialog)
    file_menu.addAction(win.open_project_action)

    win.recent_menu = file_menu.addMenu("Open &Recent")
    win._rebuild_recent_menu()
    file_menu.addSeparator()

    win.save_project_action = QAction("&Save Project", win)
    win.save_project_action.setShortcut(QKeySequence("Ctrl+S"))
    win.save_project_action.setEnabled(False)
    win.save_project_action.triggered.connect(win._on_save_project)
    file_menu.addAction(win.save_project_action)

    win.save_project_as_action = QAction("Save Project &As...", win)
    win.save_project_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
    win.save_project_as_action.setEnabled(False)
    win.save_project_as_action.triggered.connect(win._on_save_project_as)
    file_menu.addAction(win.save_project_as_action)

    win.close_clip_action = QAction("&Close Clip", win)
    win.close_clip_action.setShortcut(QKeySequence("Ctrl+W"))
    win.close_clip_action.setEnabled(False)
    win.close_clip_action.triggered.connect(win.close_video)
    file_menu.addAction(win.close_clip_action)

    win.export_action = QAction("&Export...", win)
    win.export_action.setShortcut(QKeySequence("Ctrl+E"))
    win.export_action.setEnabled(False)
    win.export_action.triggered.connect(win._on_export_dialog)
    file_menu.addAction(win.export_action)

    win.export_markers_action = QAction("Export &Markers...", win)
    win.export_markers_action.setShortcut(QKeySequence("Ctrl+Shift+M"))
    win.export_markers_action.setEnabled(False)
    win.export_markers_action.triggered.connect(win._on_export_markers_dialog)
    file_menu.addAction(win.export_markers_action)

    win.render_queue_action = QAction("Render &Queue...", win)
    win.render_queue_action.setShortcut(QKeySequence("Ctrl+Shift+Q"))
    win.render_queue_action.triggered.connect(win._show_render_queue)
    file_menu.addAction(win.render_queue_action)

    file_menu.addSeparator()
    win.settings_action = QAction("&Settings...", win)
    win.settings_action.setShortcut(QKeySequence("Ctrl+,"))
    win.settings_action.triggered.connect(win.show_settings_dialog)
    file_menu.addAction(win.settings_action)

    file_menu.addSeparator()
    exit_action = QAction("E&xit", win)
    exit_action.triggered.connect(win.close)
    file_menu.addAction(exit_action)

    edit_menu = mb.addMenu("&Edit")
    win.undo_action = QAction("&Undo", win)
    win.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
    win.undo_action.setEnabled(False)
    win.undo_action.triggered.connect(win.undo_edit)
    edit_menu.addAction(win.undo_action)

    win.redo_action = QAction("&Redo", win)
    win.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
    win.redo_action.setEnabled(False)
    win.redo_action.triggered.connect(win.redo_edit)
    edit_menu.addAction(win.redo_action)

    edit_menu.addSeparator()
    win.copy_prev_mask_action = QAction("Copy Mask from &Previous Frame", win)
    win.copy_prev_mask_action.setShortcut(QKeySequence("Ctrl+Shift+C"))
    win.copy_prev_mask_action.triggered.connect(lambda: win.copy_mask_from_neighbor(-1))
    edit_menu.addAction(win.copy_prev_mask_action)

    win.clear_mask_action = QAction("&Clear Frame Mask", win)
    win.clear_mask_action.triggered.connect(lambda: win.clear_frame_mask())
    edit_menu.addAction(win.clear_mask_action)

    win.invert_mask_action = QAction("&Invert Frame Mask", win)
    win.invert_mask_action.setShortcut(QKeySequence("Ctrl+Shift+I"))
    win.invert_mask_action.triggered.connect(lambda: win.invert_frame_mask())
    edit_menu.addAction(win.invert_mask_action)

    win.clear_range_masks_action = QAction("Clear Masks in &Range", win)
    win.clear_range_masks_action.triggered.connect(
        lambda: win.clear_masks_in_range(confirm_full=True)
    )
    edit_menu.addAction(win.clear_range_masks_action)

    win.fill_gaps_action = QAction("&Fill Mask Gaps in Range", win)
    win.fill_gaps_action.triggered.connect(win.fill_mask_gaps_in_range)
    edit_menu.addAction(win.fill_gaps_action)

    win.mask_menu = mb.addMenu("&Mask")
    win.lock_retrack_action = QAction("&Lock && Re-Track Span", win)
    win.lock_retrack_action.setShortcut(QKeySequence("Shift+R"))
    win.lock_retrack_action.triggered.connect(win.lock_and_retrack_span)
    win.mask_menu.addAction(win.lock_retrack_action)

    win.refine_matte_action = QAction("&Refine Matte", win)
    win.refine_matte_action.setShortcut(QKeySequence("Ctrl+R"))
    win.refine_matte_action.triggered.connect(lambda: win.start_matting())
    win.mask_menu.addAction(win.refine_matte_action)

    win.preview_matte_action = QAction("Preview Matte (&24f)", win)
    win.preview_matte_action.triggered.connect(lambda: win.preview_matte_24f())
    win.mask_menu.addAction(win.preview_matte_action)

    win.mask_menu.addSeparator()
    win.next_flagged_action = QAction("&Next Flagged Frame", win)
    win.next_flagged_action.triggered.connect(win.jump_next_flagged_frame)
    win.mask_menu.addAction(win.next_flagged_action)

    win.prev_flagged_action = QAction("&Previous Flagged Frame", win)
    win.prev_flagged_action.triggered.connect(win.jump_prev_flagged_frame)
    win.mask_menu.addAction(win.prev_flagged_action)

    win.next_key_action = QAction("Next Locked &Key", win)
    win.next_key_action.setShortcut(QKeySequence("Shift+Up"))
    win.next_key_action.triggered.connect(win.jump_next_locked_key)
    win.mask_menu.addAction(win.next_key_action)

    win.prev_key_action = QAction("Previous Locked Ke&y", win)
    win.prev_key_action.setShortcut(QKeySequence("Shift+Down"))
    win.prev_key_action.triggered.connect(win.jump_prev_locked_key)
    win.mask_menu.addAction(win.prev_key_action)

    layer_menu = mb.addMenu("&Layer")
    win.add_layer_action = QAction("&Add Subject Layer", win)
    win.add_layer_action.setShortcut(QKeySequence("Ctrl+Shift+N"))
    win.add_layer_action.triggered.connect(lambda: win.layers_panel.add_layer())
    layer_menu.addAction(win.add_layer_action)

    win.rename_layer_action = QAction("&Rename Active Layer", win)
    win.rename_layer_action.setShortcut(QKeySequence("F2"))
    win.rename_layer_action.triggered.connect(lambda: win.layers_panel._on_rename_clicked())
    layer_menu.addAction(win.rename_layer_action)

    win.toggle_layer_vis_action = QAction("Toggle &Visibility", win)
    win.toggle_layer_vis_action.triggered.connect(win.toggle_active_layer_visibility)
    layer_menu.addAction(win.toggle_layer_vis_action)

    win.toggle_layer_lock_action = QAction("Toggle &Lock", win)
    win.toggle_layer_lock_action.setShortcut(QKeySequence("Shift+L"))
    win.toggle_layer_lock_action.triggered.connect(win.toggle_active_layer_lock)
    layer_menu.addAction(win.toggle_layer_lock_action)

    layer_menu.addSeparator()
    win.delete_layer_action = QAction("&Delete Active Layer", win)
    win.delete_layer_action.triggered.connect(lambda: win.layers_panel.delete_layer(confirm=True))
    layer_menu.addAction(win.delete_layer_action)

    view_menu = mb.addMenu("&View")
    win.zoom_fit_action = QAction("Zoom &Fit", win)
    win.zoom_fit_action.setShortcut(QKeySequence("Ctrl+0"))
    win.zoom_fit_action.triggered.connect(lambda: win.viewer_panel.fit_to_view())
    view_menu.addAction(win.zoom_fit_action)

    win.zoom_100_action = QAction("Zoom &100%", win)
    win.zoom_100_action.triggered.connect(lambda: win.viewer_panel.zoom_100())
    view_menu.addAction(win.zoom_100_action)

    win.zoom_in_action = QAction("Zoom &In", win)
    win.zoom_in_action.setShortcuts([QKeySequence("Ctrl+="), QKeySequence("Ctrl++")])
    win.zoom_in_action.triggered.connect(lambda: win.viewer_panel.zoom_by(1.25))
    view_menu.addAction(win.zoom_in_action)

    win.zoom_out_action = QAction("Zoom &Out", win)
    win.zoom_out_action.setShortcut(QKeySequence("Ctrl+-"))
    win.zoom_out_action.triggered.connect(lambda: win.viewer_panel.zoom_by(0.8))
    view_menu.addAction(win.zoom_out_action)

    view_menu.addSeparator()
    mode_menu = view_menu.addMenu("Display &Mode")
    for mode_key, mode_label in (
        ("fill", "Overlay"),
        ("outline", "Outline"),
        ("matte", "Alpha Matte"),
        ("checkerboard", "Checkerboard"),
        ("green", "Green Screen"),
        ("magenta", "Magenta Screen"),
        ("source", "Original"),
    ):
        act = QAction(mode_label, win)
        act.triggered.connect(lambda _c=False, m=mode_key: win.viewer_panel.set_display_mode(m))
        mode_menu.addAction(act)

    win.display_mode_action = QAction("Cycle Display &Mode", win)
    win.display_mode_action.triggered.connect(lambda: win.viewer_panel.cycle_display_mode())
    view_menu.addAction(win.display_mode_action)

    view_menu.addSeparator()
    win.reset_layout_action = QAction("&Reset Workspace Layout", win)
    win.reset_layout_action.triggered.connect(win.reset_workspace_layout)
    view_menu.addAction(win.reset_layout_action)

    help_menu = mb.addMenu("&Help")
    win.quick_start_action = QAction("&Quick Start Guide...", win)
    win.quick_start_action.triggered.connect(win.show_quick_start_dialog)
    help_menu.addAction(win.quick_start_action)

    win.shortcuts_action = QAction("&Keyboard Shortcuts...", win)
    win.shortcuts_action.setShortcut(QKeySequence("F1"))
    win.shortcuts_action.triggered.connect(win.show_shortcuts_dialog)
    help_menu.addAction(win.shortcuts_action)

    win.model_manager_action = QAction("&Model Weights...", win)
    win.model_manager_action.triggered.connect(win.show_model_manager_dialog)
    help_menu.addAction(win.model_manager_action)

    help_menu.addSeparator()
    win.open_logs_action = QAction("Open &Logs Folder", win)
    win.open_logs_action.triggered.connect(win.open_logs_folder)
    help_menu.addAction(win.open_logs_action)

    win.open_data_action = QAction("Open &Data Folder", win)
    win.open_data_action.triggered.connect(win.open_data_folder)
    help_menu.addAction(win.open_data_action)

    win.copy_diagnostics_action = QAction("&Copy Diagnostics", win)
    win.copy_diagnostics_action.triggered.connect(win.copy_diagnostics_to_clipboard)
    help_menu.addAction(win.copy_diagnostics_action)

    help_menu.addSeparator()
    win.check_updates_action = QAction("Check for &Updates...", win)
    win.check_updates_action.triggered.connect(win.check_for_updates_dialog)
    help_menu.addAction(win.check_updates_action)

    win.about_action = QAction(f"&About {APP_NAME} && Licenses...", win)
    win.about_action.triggered.connect(win.show_about_dialog)
    help_menu.addAction(win.about_action)

    # Top-level Export CTA in the menu bar top-right corner
    corner = QWidget(mb)
    corner_layout = QHBoxLayout(corner)
    corner_layout.setContentsMargins(4, 2, 6, 2)
    corner_layout.setSpacing(6)

    win.export_btn = QPushButton("Export", corner)
    win.export_btn.setProperty("variant", "primary")
    win.export_btn.setIcon(make_icon("export", 13, "#FFFFFF"))
    win.export_btn.setIconSize(QSize(13, 13))
    win.export_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    win.export_btn.setFixedHeight(24)
    win.export_btn.setEnabled(False)
    win.export_btn.setToolTip("Open a video clip first to export")
    win.export_btn.clicked.connect(win._on_export_dialog)
    corner_layout.addWidget(win.export_btn)
    mb.setCornerWidget(corner, Qt.Corner.TopRightCorner)

    # Clickable GPU readiness status pill (mounted in the status bar by MainWindow)
    gpu = win.hardware.selected_gpu
    if win.hardware.ai_ready and gpu is not None:
        gpu_text = f"GPU: {gpu.name}"
        gpu_variant = "ready"
    elif gpu is not None:
        gpu_text = f"GPU: {gpu.name} (driver/VRAM)"
        gpu_variant = "warning"
    else:
        gpu_text = "GPU: unavailable"
        gpu_variant = "danger"
    win.gpu_label = StatusPill(gpu_text, variant=gpu_variant, clickable=True)
    win.gpu_label.setToolTip("Click to open Hardware & Performance settings")
    win.gpu_label.clicked.connect(win.show_settings_dialog)


def wire_signals(win: MainWindow) -> None:
    win.media_bridge.clip_opened.connect(win._on_clip_opened)
    win.media_bridge.clip_open_failed.connect(win._on_clip_open_failed)
    win.media_bridge.frame_ready.connect(win._on_frame_ready)
    win.media_bridge.worker_crashed.connect(win._on_worker_crashed)

    win.timeline_bar.frame_selected.connect(win._on_timeline_scrub)
    win.timeline_bar.strip.frame_clicked.connect(win._on_timeline_scrub)
    win.timeline_bar.play_toggled.connect(win.playback.toggle_play)
    win.timeline_bar.step_requested.connect(win.playback.step)
    win.timeline_bar.in_clicked.connect(win.set_in_point)
    win.timeline_bar.out_clicked.connect(win.set_out_point)
    win.timeline_bar.clear_range_clicked.connect(win.clear_in_out_range)
    win.timeline_bar.prev_flagged_clicked.connect(win.jump_prev_flagged_frame)
    win.timeline_bar.next_flagged_clicked.connect(win.jump_next_flagged_frame)
    win.timeline_bar.prev_key_clicked.connect(win.jump_prev_locked_key)
    win.timeline_bar.next_key_clicked.connect(win.jump_next_locked_key)
    win.timeline_bar.mask_context_menu_requested.connect(win._on_timeline_context_menu)
    win.timeline_bar.mute_toggled.connect(win._on_audio_mute_toggled)
    win.timeline_bar.volume_changed.connect(win._on_audio_volume_changed)

    win.top_canvas_bar.display_mode_selected.connect(win.viewer_panel.set_display_mode)
    win.top_canvas_bar.overlay_opacity_changed.connect(win.viewer_panel.set_overlay_opacity)
    win.top_canvas_bar.zoom_fit_clicked.connect(win.viewer_panel.fit_to_view)
    win.top_canvas_bar.zoom_100_clicked.connect(win.viewer_panel.zoom_100)
    win.top_canvas_bar.zoom_in_clicked.connect(lambda: win.viewer_panel.zoom_by(1.25))
    win.top_canvas_bar.zoom_out_clicked.connect(lambda: win.viewer_panel.zoom_by(0.8))
    win.viewer_panel.display_mode_changed.connect(win.top_canvas_bar.set_display_mode)
    win.viewer_panel.zoom_state_changed.connect(win.top_canvas_bar.set_zoom_display)
    win.viewer_panel.empty_state.open_video_clicked.connect(win._on_open_dialog)
    win.viewer_panel.empty_state.open_project_clicked.connect(win._on_open_project_dialog)
    win.viewer_panel.empty_state.recent_file_clicked.connect(win._on_open_recent_file)

    win.playback.frame_requested.connect(win._on_playback_frame_requested)
    win.playback.playing_changed.connect(win.timeline_bar.set_playing)

    win._export_progress_sig.connect(win._on_export_progress_ui)
    win._export_done_sig.connect(win._on_export_done_ui)
    win._export_failed_sig.connect(win._on_export_failed_ui)
    win._export_cancelled_sig.connect(win._on_export_cancelled_ui)

    win.tools_panel.tool_selected.connect(win._on_tool_selected)
    win.tools_panel.brush_size_changed.connect(win.viewer_panel.set_brush_size)
    win.tools_panel.brush_hardness_changed.connect(win.viewer_panel.set_brush_hardness)
    win.tools_panel.undo_prompt_clicked.connect(win.undo_prompt)
    win.tools_panel.clear_prompts_clicked.connect(win.clear_frame_prompts)
    win.tools_panel.track_backward_clicked.connect(lambda: win.start_tracking("backward"))
    win.tools_panel.track_clicked.connect(lambda: win.start_tracking("smart"))
    win.tools_panel.track_forward_clicked.connect(lambda: win.start_tracking("forward"))
    win.tools_panel.cancel_track_clicked.connect(win.cancel_active_job)
    win.tools_panel.refine_matte_clicked.connect(lambda: win.start_matting())
    win.tools_panel.refine_all_layers_clicked.connect(win.refine_all_layers)
    win.layers_panel.layers_changed.connect(win._on_layers_changed)
    win.layers_panel.layer_deleted.connect(win._on_layer_deleted)
    win.viewer_panel.edit_blocked.connect(win._on_edit_blocked)
    win.tools_panel.preview_matte_clicked.connect(lambda: win.preview_matte_24f())
    win.tools_panel.cancel_matte_clicked.connect(win.cancel_active_job)
    win.tools_panel.matting_quality_changed.connect(win._on_matting_quality_changed)
    win.inspector_panel.edge_settings_changed.connect(win.viewer_panel.set_edge_settings)

    win.viewer_panel.point_prompted.connect(win._on_point_prompted)
    win.viewer_panel.prompt_stroke_finished.connect(win._on_prompt_stroke_finished)
    win.viewer_panel.box_prompted.connect(win._on_box_prompted)
    win.viewer_panel.brush_stroke_started.connect(win._on_brush_stroke_started)
    win.viewer_panel.brush_stroke_finished.connect(win._on_brush_stroke_finished)

    win._prompt_mask_sig.connect(win._on_prompt_mask_ui)
    win._track_mask_sig.connect(win._on_track_mask_ui)
    win._track_progress_sig.connect(win._on_track_progress_ui)
    win._track_done_sig.connect(win._on_track_done_ui)
    win._track_failed_sig.connect(win._on_track_failed_ui)
    win._matte_frame_sig.connect(win._on_matte_frame_ui)
    win._matte_progress_sig.connect(win._on_matte_progress_ui)
    win._matte_done_sig.connect(win._on_matte_done_ui)
    win._matte_failed_sig.connect(win._on_matte_failed_ui)
    win._status_msg_sig.connect(win._on_status_msg_ui)
    win._prompt_failed_sig.connect(win._on_prompt_failed_ui)
    win._project_loaded_sig.connect(win._on_project_loaded_ui)
    win._project_load_failed_sig.connect(win._on_project_load_failed_ui)
    win._prewarm_done_sig.connect(win.track_ctrl._on_prewarm_done_ui)


def wire_shortcuts(win: MainWindow) -> None:
    # Single-key shortcuts and bare Delete route through guard_single_key so typing
    # in a rename box or spinbox never wipes a mask or triggers playback.
    # Actions that already have QAction.setShortcut(...) are never double-registered.
    bindings: list[tuple[str, Any, bool]] = [
        ("Space", win.playback.toggle_play, True),
        ("K", win.playback.toggle_play, True),
        ("Left", lambda: win.playback.step(-1), True),
        ("Right", lambda: win.playback.step(1), True),
        ("J", lambda: win.playback.step(-1), True),
        ("L", lambda: win.playback.step(1), True),
        (",", lambda: win.playback.step(-1), True),
        (".", lambda: win.playback.step(1), True),
        ("Shift+Left", lambda: win.playback.step(-10), False),
        ("Shift+Right", lambda: win.playback.step(10), False),
        ("Home", win.playback.go_home, True),
        ("End", win.playback.go_end, True),
        ("I", win.set_in_point, True),
        ("O", win.set_out_point, True),
        ("F", win.viewer_panel.fit_to_view, True),
        ("Z", win.viewer_panel.fit_to_view, True),
        ("1", win.viewer_panel.zoom_100, True),
        ("M", win.viewer_panel.cycle_display_mode, True),
        ("P", lambda: win._on_tool_selected("point"), True),
        ("R", lambda: win._on_tool_selected("box"), True),
        ("B", lambda: win._on_tool_selected("brush"), True),
        ("E", lambda: win._on_tool_selected("eraser"), True),
        ("H", lambda: win._on_tool_selected("pan"), True),
        ("V", win.toggle_active_layer_visibility, True),
        ("Delete", lambda: win.clear_frame_mask(), True),
        ("[", lambda: win.tools_panel.set_brush_size(win.tools_panel.brush_size() - 4), True),
        ("]", lambda: win.tools_panel.set_brush_size(win.tools_panel.brush_size() + 4), True),
        (
            "Shift+[",
            lambda: win.tools_panel.set_brush_hardness(win.tools_panel.brush_hardness() - 10),
            False,
        ),
        (
            "Shift+]",
            lambda: win.tools_panel.set_brush_hardness(win.tools_panel.brush_hardness() + 10),
            False,
        ),
        ("T", lambda: win.start_tracking("smart"), True),
        ("Shift+T", lambda: win.start_tracking("backward"), False),
        ("Alt+T", lambda: win.start_tracking("forward"), False),
        ("Ctrl+Right", win.jump_next_flagged_frame, False),
        ("Ctrl+Left", win.jump_prev_flagged_frame, False),
        ("Alt+Right", win.jump_next_flagged_frame, False),
        ("Alt+Left", win.jump_prev_flagged_frame, False),
        ("Ctrl+M", win.toggle_audio_mute, False),
        ("?", win.show_shortcuts_dialog, True),
        ("Escape", win.cancel_active_job, False),
    ]
    win._shortcuts = []
    for seq, slot, is_single in bindings:
        sc = QShortcut(QKeySequence(seq), win)
        sc.setContext(Qt.ShortcutContext.WindowShortcut)
        sc.activated.connect(guard_single_key(slot) if is_single else slot)
        win._shortcuts.append(sc)


def flush_track_mask_buffer(win: MainWindow, *, obj_id: int | None = None) -> None:
    """Flush buffered ``track.mask`` frames to ``MaskStore`` via ``put_masks_batch``."""
    store = win._mask_store
    lock = getattr(win, "_track_buffer_lock", None)
    buf_map: dict[int, dict[int, tuple[NDArray[np.uint8], Literal["ai", "locked"]]]] | None = (
        getattr(win, "_track_mask_buffer", None)
    )
    if store is None or buf_map is None:
        return
    drained: list[tuple[int, dict[int, tuple[NDArray[np.uint8], Literal["ai", "locked"]]]]] = []
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        if obj_id is not None:
            batch = buf_map.pop(obj_id, None)
            if batch:
                drained.append((obj_id, batch))
        else:
            for oid, batch in list(buf_map.items()):
                if batch:
                    drained.append((oid, batch))
            buf_map.clear()
    for oid, batch in drained:
        store.put_masks_batch(batch, delete_alpha=True, obj_id=oid)


def handle_supervisor_event(win: MainWindow, role: str, msg: Message) -> None:
    win.media_bridge.handle_supervisor_event(role, msg)
    if role in ("matting", "gpu") and (
        msg.name.startswith("matte.")
        or (msg.name == "progress" and win._active_matte_run_id is not None)
        or (msg.name == "worker.crashed" and win._active_matte_run_id is not None)
    ):
        if msg.name == "progress":
            run_id = win._active_matte_run_id
            if run_id is None or win._cancelling_matte:
                return
            done = int(msg.payload.get("done", 0))
            total = int(msg.payload.get("total", 1))
            eta_s = float(msg.payload.get("eta_s", 0.0))
            stage_ms = msg.payload.get("stage_ms")
            gpu_ms = float(stage_ms.get("gpu", 0.0)) if isinstance(stage_ms, dict) else 0.0
            eta_text = f"ETA {eta_s:.1f}s"
            if gpu_ms > 0.0:
                spf, slowdown = win._thermal_monitor.record_frame(gpu_ms / 1000.0)
                eta_text = f"{spf:.2f} s/f · {eta_text}"
                if slowdown:
                    eta_text += " · ⚠ Thermal slowdown"
            win._matte_progress_sig.emit(run_id, done, total, eta_text)
        elif msg.name == "matte.done":
            win._matte_error_msg = None
            win._matte_done_event.set()
        elif msg.name == "matte.error":
            win._matte_error_msg = str(msg.payload.get("detail", "Matting failed."))
            win._matte_done_event.set()
        elif msg.name == "worker.crashed":
            with win._matting_load_lock:
                win._matting_loaded = False
                win._matting_loaded_budget_mp = None
            with win._tracker_load_lock:
                win._tracker_loaded = False
                win._loaded_tracker_seg = None
            win._matte_error_msg = "GPU worker stopped unexpectedly."
            win._matte_done_event.set()
        return
    if role not in ("tracker", "gpu"):
        return
    if msg.name == "track.mask":
        desc = FrameDescriptor.from_dict(msg.payload["mask"])
        raw = read_shm_frame(desc)
        with contextlib.suppress(Exception):
            win.supervisor.send_command(role, "shm.ack", {"shm": desc.shm})
        run_id = win._active_track_run_id
        if run_id is None or win._cancelling_track:
            return
        fidx = int(msg.payload["frame"])
        bounds = win._active_track_write_bounds
        if bounds is not None and not (bounds[0] <= fidx <= bounds[1]):
            return
        mask_u8 = np.frombuffer(raw, dtype=np.uint8).reshape((desc.h, desc.w)).copy()
        area_px = int(msg.payload.get("area_px", 0))
        ev_obj_id = parse_obj_id(msg.payload.get("obj_id", 1))
        if win._mask_store is not None:
            lock = getattr(win, "_track_buffer_lock", None)
            buf_map: (
                dict[int, dict[int, tuple[NDArray[np.uint8], Literal["ai", "locked"]]]] | None
            ) = getattr(win, "_track_mask_buffer", None)
            if lock is not None and buf_map is not None:
                flush_batch: dict[int, tuple[NDArray[np.uint8], Literal["ai", "locked"]]] | None = (
                    None
                )
                with lock:
                    obj_buf = buf_map.setdefault(ev_obj_id, {})
                    obj_buf[fidx] = (mask_u8, "ai")
                    if len(obj_buf) >= win._mask_store.chunk_size:
                        flush_batch = buf_map.pop(ev_obj_id)
                if flush_batch:
                    win._mask_store.put_masks_batch(
                        flush_batch, delete_alpha=True, obj_id=ev_obj_id
                    )
            elif win._mask_store.put_mask(fidx, mask_u8, key_flag="ai", obj_id=ev_obj_id):
                win._mask_store.delete_alpha(fidx, obj_id=ev_obj_id)
        # Strip/preview track the active layer only (Stage 3B); other subjects
        # are stored silently under their own obj_id. Throttle 921 KB mask_u8
        # signal payloads to ~9 Hz (110 ms) except for the displayed frame.
        if ev_obj_id == parse_obj_id(getattr(win, "_active_obj_id", 1)):
            now_t = time.perf_counter()
            last_emit_t = float(getattr(win, "_last_track_sig_emit_t", 0.0))
            send_mask = fidx == win.playback.current_frame or (now_t - last_emit_t) >= 0.11
            if send_mask:
                setattr(win, "_last_track_sig_emit_t", now_t)  # noqa: B010
            win._track_mask_sig.emit(run_id, fidx, mask_u8 if send_mask else None, area_px)
    elif msg.name == "progress":
        run_id = win._active_track_run_id
        if run_id is None or win._cancelling_track:
            return
        done = int(msg.payload.get("done", 0))
        total = int(msg.payload.get("total", 1))
        eta_s = float(msg.payload.get("eta_s", 0.0))
        win._track_progress_sig.emit(run_id, done, total, f"ETA {eta_s:.1f}s")
    elif msg.name == "track.done":
        flush_track_mask_buffer(win)
        win._track_error_msg = None
        win._track_done_event.set()
    elif msg.name == "track.error":
        flush_track_mask_buffer(win)
        win._track_error_msg = str(msg.payload.get("detail", "Tracking failed."))
        win._track_done_event.set()
    elif msg.name == "worker.crashed":
        flush_track_mask_buffer(win)
        with win._tracker_load_lock:
            win._tracker_loaded = False
            win._loaded_tracker_seg = None
        win._track_error_msg = "Tracker worker stopped unexpectedly."
        win._track_done_event.set()
