"""Regression tests for v0.2.0 live walkthrough fixes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QKeySequence
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.app.model_manager_dialog import ModelManagerDialog
from stridit.core.config import AppConfig
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.segments import plan_segments


def test_plan_segments_backward_only_no_redundant_forward() -> None:
    """Backward-only tracking from anchor == end_frame should not emit a 1-frame forward segment."""
    segs = plan_segments(0, 50, anchor_frame=50, max_segment_frames=300)
    assert len(segs) == 1
    assert segs[0].direction == "backward"
    assert segs[0].start_frame == 0
    assert segs[0].end_frame == 50
    assert segs[0].handoff_from_frame is None


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def test_flagged_frame_shortcuts_and_empty_status(tmp_path: Path) -> None:
    _ensure_qapp()
    ws = WorkspaceManager(data_root=tmp_path)
    win = MainWindow(
        config=AppConfig(keep_session_for_resume=False),
        workspace=ws,
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    try:
        # Both Ctrl+Right/Left and Alt+Right/Left are registered with WindowShortcut context
        seqs = {sc.key().toString() for sc in win._shortcuts}
        assert QKeySequence("Ctrl+Right").toString() in seqs
        assert QKeySequence("Ctrl+Left").toString() in seqs
        assert all(sc.context() == Qt.ShortcutContext.WindowShortcut for sc in win._shortcuts)

        # Empty flagged frames -> clear status bar message instead of silent no-op
        win._flagged_frames = []
        assert win.jump_next_flagged_frame() is None
        assert "No flagged flicker frames" in win.statusBar().currentMessage()

        # Non-empty flagged frames -> jumps and reports index
        win.playback.configure(20, 24.0)
        win.timeline_bar.configure(20, 24.0)
        win._flagged_frames = [4, 12]
        assert win.jump_next_flagged_frame() == 4
        assert win.playback.current_frame == 4
        assert win.jump_next_flagged_frame() == 12
        assert win.jump_prev_flagged_frame() == 4
    finally:
        win.shutdown_services()
        win.close()


def test_live_matte_sync_and_user_scrub_pause(tmp_path: Path) -> None:
    _ensure_qapp()
    ws = WorkspaceManager(data_root=tmp_path)
    win = MainWindow(
        config=AppConfig(keep_session_for_resume=False),
        workspace=ws,
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    try:
        win.playback.configure(30, 24.0)
        win.timeline_bar.configure(30, 24.0)
        win.viewer_panel.set_frame(0, QImage(16, 16, QImage.Format.Format_RGB888))
        win._active_matte_run_id = 7
        win._cancelling_matte = False
        win._last_matte_preview_t = 0.0
        win._matte_user_scrubbed = False

        alpha = np.full((16, 16), 180, dtype=np.uint8)
        win.matte_ctrl._on_matte_frame_ui(7, 5, alpha)
        assert win._strip_states[5] == "refined"
        assert win.playback.current_frame == 5

        # Manual scrub pauses auto-follow during matting
        win._on_timeline_scrub(12)
        assert win._matte_user_scrubbed is True
        win._last_matte_preview_t = 0.0
        win.matte_ctrl._on_matte_frame_ui(7, 8, alpha)
        assert win.playback.current_frame == 12
    finally:
        win.shutdown_services()
        win.close()


def test_sessions_dir_empty_after_normal_close(tmp_path: Path) -> None:
    _ensure_qapp()
    ws = WorkspaceManager(data_root=tmp_path)
    # Create a stale unlocked orphan session folder
    orphan = ws.sessions_dir / "stale_orphan_123"
    orphan.mkdir(parents=True, exist_ok=True)
    (orphan / "dummy.txt").write_text("stale", encoding="utf-8")

    win = MainWindow(
        config=AppConfig(keep_session_for_resume=False),
        workspace=ws,
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    sess = ws.create_session(media_identity={"path": "dummy.mp4"})
    win._active_session = sess
    win._mask_store = MaskStore(sess.session_dir, width=16, height=16)
    win._mask_store.put_mask(0, np.full((16, 16), 255, dtype=np.uint8), key_flag="locked")

    win.shutdown_services()
    win.close()

    remaining = list(ws.sessions_dir.iterdir()) if ws.sessions_dir.is_dir() else []
    assert remaining == []


def test_model_manager_shows_models_folder_label(tmp_path: Path) -> None:
    _ensure_qapp()
    cfg = AppConfig(models_dir=str(tmp_path / "custom_models"))
    dlg = ModelManagerDialog(config=cfg, verify_on_open=False)
    try:
        assert "Models Folder:" in dlg.models_folder_label.text()
        assert "custom_models" in dlg.models_folder_label.text()
    finally:
        dlg.close()


def test_load_app_icon_returns_multi_res_vector_icon() -> None:
    _ensure_qapp()
    from stridit.app.main_window import load_app_icon

    icon = load_app_icon()
    assert icon is not None
    assert not icon.isNull()
    sizes = {(s.width(), s.height()) for s in icon.availableSizes()}
    assert (16, 16) in sizes
    assert (32, 32) in sizes
    assert (48, 48) in sizes


def test_empty_state_matches_viewer_rect_on_cold_launch() -> None:
    app = _ensure_qapp()
    from stridit.app.viewer import ViewerWidget

    viewer = ViewerWidget()
    try:
        viewer.resize(960, 540)
        viewer.show()
        app.processEvents()
        assert viewer.empty_state.geometry() == viewer.rect()
        viewer.resize(1280, 720)
        app.processEvents()
        assert viewer.empty_state.geometry() == viewer.rect()
    finally:
        viewer.close()


def test_live_track_mask_read_through_and_hint_dismissal(tmp_path: Path) -> None:
    _ensure_qapp()
    ws = WorkspaceManager(data_root=tmp_path)
    win = MainWindow(
        config=AppConfig(),
        workspace=ws,
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    try:
        sess = ws.create_session(media_identity={"path": "dummy.mp4"})
        win._active_session = sess
        win._mask_store = MaskStore(sess.session_dir, width=16, height=16)

        live_mask = np.full((16, 16), 255, dtype=np.uint8)
        with win._track_buffer_lock:
            win._track_mask_buffer[1] = {7: (live_mask, "ai")}
        # MaskStore does not have frame 7 yet, but read-through returns it immediately.
        assert win._mask_store.get_mask(7, obj_id=1) is None
        fetched = win._get_mask_for_display(7, obj_id=1)
        assert fetched is not None
        assert int(fetched[0, 0]) == 255

        # Onboarding hint auto-dismisses when a mask or prompt is applied.
        win.viewer_panel.set_show_unmasked_hint(True)
        assert win.viewer_panel._show_unmasked_hint is True
        win.viewer_panel.set_mask(live_mask)
        assert win.viewer_panel._show_unmasked_hint is False
    finally:
        win.shutdown_services()
        win.close()


def test_single_cancel_button_visible_per_job_type(tmp_path: Path) -> None:
    _ensure_qapp()
    ws = WorkspaceManager(data_root=tmp_path)
    win = MainWindow(
        config=AppConfig(),
        workspace=ws,
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    try:
        win.job_state.begin_tracking(10)
        assert not win.tools_panel.cancel_track_btn.isHidden()
        assert win.cancel_job_btn.isHidden()

        win.job_state.begin_cancelling()
        assert not win.tools_panel.cancel_track_btn.isHidden()
        assert win.cancel_job_btn.isHidden()
        assert win.cancel_job_btn.text() == "Cancelling..."

        win.job_state.finish("JOBS: idle")
        assert win.tools_panel.cancel_track_btn.isHidden()
        assert win.cancel_job_btn.isHidden()

        win.job_state.begin_matting(10)
        assert not win.tools_panel.cancel_matte_btn.isHidden()
        assert win.cancel_job_btn.isHidden()
        win.job_state.finish("JOBS: idle")

        win.job_state.begin_exporting(10, "JOBS: Exporting...")
        assert win.tools_panel.cancel_track_btn.isHidden()
        assert win.tools_panel.cancel_matte_btn.isHidden()
        assert not win.cancel_job_btn.isHidden()
        win.job_state.finish("JOBS: idle")
    finally:
        win.shutdown_services()
        win.close()
