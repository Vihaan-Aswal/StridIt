"""Offscreen UI integration tests for M4 Batch 1 corrections and prompt-stroke UX."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.workspace import WorkspaceManager


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _ready_hw() -> HardwareReport:
    gpu = GpuInfo(
        index=0,
        name="NVIDIA GeForce GTX 1650 Ti",
        vram_total_mb=4096,
        vram_free_mb=3600,
        pci_bus_id="0000:01:00.0",
    )
    return HardwareReport(
        gpus=(gpu,),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=200.0,
        power_source="ac",
    )


def _mouse_ev(
    ev_type: QEvent.Type,
    pos: QPointF,
    btn: Qt.MouseButton,
    buttons: Qt.MouseButton,
) -> QMouseEvent:
    return QMouseEvent(
        ev_type,
        pos,
        pos,
        btn,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )


def test_point_button_disappearing_stroke_and_undo_revert(
    stridit_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=_ready_hw(), show_error_dialogs=False)
    win.viewer_panel.resize(400, 300)
    win.viewer_panel.show()

    session = ws.create_session(media_identity={"path": "D:/fake/c.mp4"})
    win._active_session = session
    win._on_clip_opened(
        {
            "path": "D:/fake/c.mp4",
            "display_w": 400,
            "display_h": 300,
            "frame_count": 5,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
        }
    )
    # Prevent actual worker spawn on prompt
    monkeypatch.setattr(win, "_run_prompt_async", lambda _idx: None)

    img = QImage(400, 300, QImage.Format.Format_RGB888)
    img.fill(60)
    win.viewer_panel.set_frame(0, img)

    assert win.tools_panel.point_btn.isChecked()
    assert ":checked" in win.tools_panel.point_btn.styleSheet()

    # Drag a positive stroke in Point (+/-) mode
    win.viewer_panel.mousePressEvent(
        _mouse_ev(
            QEvent.Type.MouseButtonPress,
            QPointF(50.0, 150.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        )
    )
    for x in (100.0, 150.0, 200.0, 250.0):
        win.viewer_panel.mouseMoveEvent(
            _mouse_ev(
                QEvent.Type.MouseMove,
                QPointF(x, 150.0),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
            )
        )
    # Stroke is visible during drag
    assert len(win.viewer_panel._prompt_stroke_pts) >= 4

    win.viewer_panel.mouseReleaseEvent(
        _mouse_ev(
            QEvent.Type.MouseButtonRelease,
            QPointF(250.0, 150.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        )
    )
    # Disappearing stroke: immediately cleared on release, sampled points stored
    assert win.viewer_panel._prompt_stroke_pts == []
    pts, _ = win._frame_prompts[0]
    assert len(pts) >= 3
    assert all(lbl == 1 for _, _, lbl in pts)

    # One Ctrl+Z / undo_edit reverts the whole stroke cleanly
    assert win.undo_edit() is True
    assert 0 not in win._frame_prompts

    win.close()
    app.processEvents()


def test_brush_eraser_painting_locking_and_undo_redo(stridit_data_dir: Path) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=_ready_hw(), show_error_dialogs=False)
    win.viewer_panel.resize(320, 240)
    win.viewer_panel.show()

    session = ws.create_session(media_identity={"path": "D:/fake/c2.mp4"})
    win._active_session = session
    win._on_clip_opened(
        {
            "path": "D:/fake/c2.mp4",
            "display_w": 320,
            "display_h": 240,
            "frame_count": 4,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
        }
    )
    store = win._mask_store
    assert store is not None

    # Seed frame 0 and frame 1 with soft alpha so we verify per-frame invalidation
    soft = np.full((240, 320), 100, dtype=np.uint8)
    store.put_mask(0, np.zeros((240, 320), dtype=np.uint8), key_flag="ai")
    store.put_alpha(0, soft)
    store.put_alpha(1, soft)

    img = QImage(320, 240, QImage.Format.Format_RGB888)
    img.fill(100)
    win.viewer_panel.set_frame(0, img, mask_u8=soft.copy())

    # Switch to Brush, adjust size via setter (same as '[' / ']')
    win._on_tool_selected("brush")
    assert win.tools_panel.brush_btn.isChecked()
    win.tools_panel.set_brush_size(28)
    assert win.viewer_panel._brush_size == 28

    win.viewer_panel.mousePressEvent(
        _mouse_ev(
            QEvent.Type.MouseButtonPress,
            QPointF(80.0, 120.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        )
    )
    win.viewer_panel.mouseMoveEvent(
        _mouse_ev(
            QEvent.Type.MouseMove,
            QPointF(160.0, 120.0),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
        )
    )
    win.viewer_panel.mouseReleaseEvent(
        _mouse_ev(
            QEvent.Type.MouseButtonRelease,
            QPointF(160.0, 120.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        )
    )
    app.processEvents()

    assert win.viewer_panel.last_paint_ms < 33.0
    assert store.get_key_flag(0) == "locked"
    assert win._strip_states[0] == "locked"
    edited_a = store.get_alpha(0)
    assert edited_a is not None and int(edited_a[120, 120]) == 255
    # Frame 1 soft alpha untouched
    assert store.has_alpha(1)

    # Undo restores original alpha & AI flag, Redo restores painted alpha & locked flag
    assert win.undo_edit() is True
    restored_a = store.get_alpha(0)
    assert restored_a is not None and int(restored_a[120, 120]) == 100
    assert store.get_key_flag(0) == "ai"

    assert win.redo_edit() is True
    redone_a = store.get_alpha(0)
    assert redone_a is not None and int(redone_a[120, 120]) == 255
    assert store.get_key_flag(0) == "locked"

    win.close()
    app.processEvents()
