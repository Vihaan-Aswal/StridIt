"""Unit tests for StridIt v1.1 Wave 2 workspace overhaul."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.app.viewer import DISPLAY_MODES, ViewerWidget
from stridit.core.config import load_config
from stridit.core.hardware import GpuInfo, HardwareReport


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def _make_hw() -> HardwareReport:
    return HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3500,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=100.0,
        power_source="ac",
    )


def test_pan_from_fit_preserves_effective_zoom() -> None:
    _ensure_app()
    viewer = ViewerWidget()
    viewer.resize(800, 600)
    img = QImage(400, 200, QImage.Format.Format_RGB888)
    img.fill(40)
    viewer.set_frame(0, img)

    # Fit mode scale = min(800/400, 600/200) = 2.0
    assert viewer.effective_zoom == pytest.approx(2.0)

    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(400.0, 300.0),
        QPointF(400.0, 300.0),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(420.0, 310.0),
        QPointF(420.0, 310.0),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.MiddleButton,
        Qt.KeyboardModifier.NoModifier,
    )
    rel = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(420.0, 310.0),
        QPointF(420.0, 310.0),
        Qt.MouseButton.MiddleButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    viewer.mousePressEvent(press)
    viewer.mouseMoveEvent(move)
    viewer.mouseReleaseEvent(rel)

    # Zoom must NOT snap to 1.0 when panning from Fit mode
    assert viewer.effective_zoom == pytest.approx(2.0)
    viewer.close()


def test_hold_backslash_peeks_original_and_restores(stridit_data_dir: Path) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        assert "magenta" in DISPLAY_MODES
        win.viewer_panel.set_display_mode("magenta")
        assert win.viewer_panel.display_mode == "magenta"

        def _peeking() -> bool:
            return win.viewer_panel.is_peeking_original

        assert not _peeking()

        press = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier
        )
        rel = QKeyEvent(
            QEvent.Type.KeyRelease, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier
        )
        win.keyPressEvent(press)
        assert _peeking() is True
        assert win.viewer_panel.display_mode == "magenta"

        win.keyReleaseEvent(rel)
        assert _peeking() is False
        assert win.viewer_panel.display_mode == "magenta"
    finally:
        win.close()


def test_unsaved_changes_close_guard_bypassed_by_default_and_opt_in(
    stridit_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    win._project_dirty = True
    # By default in pytest/offscreen, close prompt is suppressed
    assert win._should_prompt_unsaved_on_close() is False

    # Opt-in flag activates prompt; returning False from show_confirm cancels close
    win._prompt_unsaved_on_close_in_tests = True
    assert win._should_prompt_unsaved_on_close() is True
    called: list[str] = []

    def _deny_close(*_a: object, **_kw: object) -> bool:
        called.append("prompted")
        return False

    monkeypatch.setattr("stridit.app.main_window.show_confirm", _deny_close)
    win.close()
    assert called == ["prompted"]
    assert win._cleaned_up is False

    # Allow clean teardown
    win._prompt_unsaved_on_close_in_tests = False
    win.close()
    assert win._cleaned_up is True


def test_stale_matte_indicators_and_layout_reset(stridit_data_dir: Path) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        win._dirty_matte_frames = {(1, 3), (1, 4), (1, 5)}
        win._sync_stale_matte_indicators()
        assert "3 stale" in win.tools_panel.refine_matte_btn.text()
        assert not win.layers_panel.stale_dots[1].isHidden()

        win._dirty_matte_frames.clear()
        win._sync_stale_matte_indicators()
        assert win.tools_panel.refine_matte_btn.text() == "Refine Matte"
        assert win.layers_panel.stale_dots[1].isHidden()

        win.reset_workspace_layout()
        assert win.config.workspace_splitter_sizes == ()
        assert win.config.clip_meta_collapsed is None
    finally:
        win.close()


def test_v100_config_json_backward_compat(tmp_path: Path) -> None:
    cfg_path = tmp_path / "legacy_config.json"
    v100_payload = {
        "keep_session_for_resume": False,
        "quality_default": "final",
        "matte_preset_default": "prores422hq_gray",
        "matting_engine": "matanyone_e",
        "matting_budget_mp": 0.42,
        "refine_edges": False,
        "vram_cap_gb": 3.2,
        "ram_budget_gb": 10.0,
        "proxy_max_h": 720,
        "log_max_mb": 5,
        "log_files": 3,
        "models_dir": None,
        "default_export_dir": None,
        "first_run_completed": True,
        "autosave_interval_s": 60,
        "audio_volume": 0.85,
        "audio_muted": False,
    }
    cfg_path.write_text(json.dumps(v100_payload), encoding="utf-8")
    loaded = load_config(cfg_path)
    assert loaded.first_run_completed is True
    assert loaded.audio_volume == pytest.approx(0.85)
    assert loaded.recent_files == ()
    assert loaded.workspace_splitter_sizes == ()
    assert loaded.clip_meta_collapsed is None


def test_top_level_export_btn_state_and_gpu_status_pill(stridit_data_dir: Path) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        assert win.export_btn.isEnabled() is False
        assert win.gpu_label.text().startswith("GPU:")
        assert "1650 Ti" in win.gpu_label.text()

        win._on_clip_opened(
            {
                "path": str(stridit_data_dir / "clip.mp4"),
                "frame_count": 24,
                "display_w": 640,
                "display_h": 360,
                "r_frame_rate": "24/1",
            }
        )
        assert win.export_btn.isEnabled() is True

        win.close_video()
        assert win.export_btn.isEnabled() is False
    finally:
        win.close()


def test_qc_segmented_control_sync_and_hold_backslash(stridit_data_dir: Path) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        seg = win.top_canvas_bar.qc_segmented
        assert seg.current_key() == "fill"

        outline_btn = seg.button("outline")
        assert outline_btn is not None
        outline_btn.click()
        assert win.viewer_panel.display_mode == "outline"
        assert seg.current_key() == "outline"
        assert win.top_canvas_bar._opacity_container.isHidden()

        # Cycle mode via viewer (M shortcut target)
        win.viewer_panel.cycle_display_mode()
        assert seg.current_key() == win.viewer_panel.display_mode

        # Hold backslash peeks Original visually and restores on release
        prev_mode = win.viewer_panel.display_mode
        press = QKeyEvent(
            QEvent.Type.KeyPress, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier
        )
        rel = QKeyEvent(
            QEvent.Type.KeyRelease, Qt.Key.Key_Backslash, Qt.KeyboardModifier.NoModifier
        )
        win.keyPressEvent(press)
        assert seg.current_key() == "source"
        win.keyReleaseEvent(rel)
        assert seg.current_key() == prev_mode
    finally:
        win.close()


def test_overlay_opacity_clamping_and_live_composite(stridit_data_dir: Path) -> None:
    import numpy as np

    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        img = QImage(16, 16, QImage.Format.Format_RGB888)
        img.fill(0)
        mask = np.full((16, 16), 255, dtype=np.uint8)
        win.viewer_panel.set_frame(0, img, mask_u8=mask)
        win.viewer_panel.set_display_mode("fill")

        win.viewer_panel.set_overlay_opacity(0.05)
        assert win.viewer_panel.overlay_opacity == pytest.approx(0.15)
        low_r = win.viewer_panel._comp_buf[0, 0, 0] if win.viewer_panel._comp_buf is not None else 0

        win.top_canvas_bar.overlay_opacity_slider.setValue(85)
        assert win.viewer_panel.overlay_opacity == pytest.approx(0.85)
        assert win.top_canvas_bar.overlay_opacity_label.text() == "85%"
        high_r = (
            win.viewer_panel._comp_buf[0, 0, 0] if win.viewer_panel._comp_buf is not None else 0
        )
        assert int(high_r) > int(low_r)

        win.viewer_panel.set_overlay_opacity(1.5)
        assert win.viewer_panel.overlay_opacity == pytest.approx(0.90)
    finally:
        win.close()


def test_top_canvas_bar_no_clipping_in_brush_mode_at_1280x720(stridit_data_dir: Path) -> None:
    app = _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        win.resize(1280, 720)
        win.show()
        win._on_tool_selected("brush")
        app.processEvents()
        bar = win.top_canvas_bar
        assert bar.sizeHint().width() <= bar.width()
        assert bar.zoom_100_btn.geometry().right() <= bar.rect().right()
    finally:
        win.close()


def test_layer3_pipeline_humanized_quality_and_refine_icon(stridit_data_dir: Path) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        combo = win.tools_panel.matte_quality_combo
        labels = [combo.itemText(i) for i in range(combo.count())]
        data = [float(combo.itemData(i)) for i in range(combo.count())]
        assert labels == ["Fast (720p)", "Balanced (1080p)", "Full Detail (Native)"]
        assert data == pytest.approx([0.42, 0.94, 2.07])

        # Refine Matte icon is always non-null across idle, active, and stale states
        assert not win.tools_panel.refine_matte_btn.icon().isNull()
        win.tools_panel.set_has_masks(True)
        assert not win.tools_panel.refine_matte_btn.icon().isNull()
        win.tools_panel.set_stale_matte_count(3)
        assert not win.tools_panel.refine_matte_btn.icon().isNull()
    finally:
        win.close()


def test_layer3_inline_rename_escape_and_swatch_popover() -> None:
    _ensure_app()
    from stridit.app.layers_panel import LayersPanel

    panel = LayersPanel()
    try:
        # Escape cancels inline rename without mutating layer name
        edit = panel.start_inline_rename(1)
        assert edit is not None
        edit.setText("ShouldNotSave")
        esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        edit.keyPressEvent(esc)
        assert panel.layers()[0].name == "Subject 1"

        # Clicking a swatch in the dark popover updates layer color directly
        panel.swatch_buttons[1].click()
        assert panel._color_popover is not None
        panel._color_popover.swatch_buttons[2].click()
        assert panel.layers()[0].color_rgb == (34, 197, 94)
    finally:
        panel.close()


def test_layer3_inspector_tabs_humanized_fps_and_1280x720_fit(stridit_data_dir: Path) -> None:
    app = _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        win.inspector_panel.set_source_info(
            {
                "path": "D:/clips/hero.mov",
                "codec": "prores",
                "display_w": 1920,
                "display_h": 1080,
                "coded_w": 1920,
                "coded_h": 1080,
                "r_frame_rate": "24000/1001",
                "avg_frame_rate": "24000/1001",
                "vfr": False,
                "frame_count": 120,
                "duration_s": 5.0,
                "pix_fmt": "yuv422p10le",
                "bit_depth": 10,
            }
        )
        assert win.inspector_panel._fields["fps"].text() == "23.98 fps"
        assert win.inspector_panel._fields["frames"].text() == "120 frames · 5.00 s"
        assert win.inspector_panel._fields["pix_fmt"].text() == "10-bit (yuv422p10le)"

        win.inspector_panel.set_source_info(
            {
                "path": "D:/clips/pal.mp4",
                "r_frame_rate": "25/1",
                "avg_frame_rate": "25/1",
                "vfr": False,
                "frame_count": 50,
                "duration_s": 2.0,
                "pix_fmt": "yuv420p",
                "bit_depth": 8,
            }
        )
        assert win.inspector_panel._fields["fps"].text() == "25 fps"

        win.resize(1280, 720)
        win.show()
        app.processEvents()
        assert win.inspector_panel.inspector_tabs.current_key() == "edge"
        info_btn = win.inspector_panel.inspector_tabs.button("info")
        assert info_btn is not None
        info_btn.click()
        assert win.inspector_panel.inspector_tabs.current_key() == "info"
        assert win.inspector_panel.height() > 0
        assert win.pipeline_card.height() <= 180
    finally:
        win.close()


def test_layer4_timeline_36px_ruler_ticks_and_hover_ghost() -> None:
    _ensure_app()
    from stridit.app.timeline import TimelineTrackWidget, _compute_ruler_ticks

    track = TimelineTrackWidget()
    try:
        assert track.height() == 36
        track.resize(800, 36)
        track.set_total_frames(240)

        ticks_1x = _compute_ruler_ticks(240, 800.0, 1.0, 0.0, min_px_spacing=64.0)
        assert len(ticks_1x) >= 4
        for a, b in zip(ticks_1x, ticks_1x[1:], strict=False):
            assert b[1] - a[1] >= 64.0 - 1e-6

        ticks_4x = _compute_ruler_ticks(240, 800.0, 4.0, 0.25, min_px_spacing=64.0)
        assert len(ticks_4x) >= 4
        for a, b in zip(ticks_4x, ticks_4x[1:], strict=False):
            assert b[1] - a[1] >= 64.0 - 1e-6

        def _hover() -> int | None:
            return track._hover_frame

        assert _hover() is None
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(400.0, 18.0),
            QPointF(400.0, 18.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        track.mouseMoveEvent(move)
        assert _hover() is not None
        track.leaveEvent(QEvent(QEvent.Type.Leave))
        assert _hover() is None
    finally:
        track.close()


def test_layer4_humanized_status_bar_and_battery_pill(stridit_data_dir: Path) -> None:
    _ensure_app()
    win = MainWindow(hardware_report=_make_hw(), show_error_dialogs=False, enable_prewarm=False)
    try:
        assert win.jobs_label.text() == "Ready"
        assert "JOBS:" not in win.jobs_label.text()

        win.job_state.begin_prewarming()
        assert win.jobs_label.text() == "Preparing AI tracker…"
        win.job_state.finish()
        assert win.jobs_label.text() == "Ready"

        win.job_state.begin_tracking(24)
        assert win.jobs_label.text() == "Tracking (0%)"
        win.job_state.finish()
        assert win.jobs_label.text() == "Ready"

        win.job_state.begin_matting(24)
        assert win.jobs_label.text() == "Refining matte (0%)"
        win.job_state.finish()
        assert win.jobs_label.text() == "Ready"

        win.update_power_status("battery")
        assert not win.power_label.isHidden()
        assert "battery" in win.power_label.text().lower()
        win.update_power_status("ac")
        assert win.power_label.isHidden()
    finally:
        win.close()
