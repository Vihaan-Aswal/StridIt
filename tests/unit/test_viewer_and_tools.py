"""Unit tests for M3-07/M3-11 ViewerWidget coords, overlays, and MaskStateStrip."""

from __future__ import annotations

import os

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QImage,
    QInputDevice,
    QMouseEvent,
    QNativeGestureEvent,
    QPointingDevice,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication

from stridit.app.timeline import MaskStateStrip
from stridit.app.tools_panel import ToolsPanel
from stridit.app.viewer import DISPLAY_MODES, ViewerWidget
from stridit.core.errors import InternalError, exception_to_vmt_error, format_error_for_user


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_viewer_widget_to_image_coords_fit_100_zoom_and_pan() -> None:
    _ensure_offscreen_app()
    viewer = ViewerWidget()
    viewer.resize(800, 600)
    img = QImage(400, 200, QImage.Format.Format_RGB888)
    img.fill(0)
    viewer.set_frame(0, img)

    # Fit mode: 400x200 into 800x600 -> scale 2.0 -> target_rect (0, 100, 800, 400)
    rect = viewer.target_rect()
    assert abs(rect.width() - 800.0) < 1e-3 and abs(rect.height() - 400.0) < 1e-3
    assert viewer.widget_to_image_coords(QPointF(400.0, 50.0)) is None  # letterbox bar
    center = viewer.widget_to_image_coords(QPointF(400.0, 300.0))
    assert center is not None
    assert abs(center[0] - 200.0) < 1.0 and abs(center[1] - 100.0) < 1.0

    # 100% mode: target_rect (200, 200, 400, 200)
    viewer.zoom_100()
    c100 = viewer.widget_to_image_coords(QPointF(200.0, 200.0))
    assert c100 is not None
    assert abs(c100[0]) < 1.0 and abs(c100[1]) < 1.0

    # 200% zoom
    viewer.set_zoom(2.0)
    c200 = viewer.widget_to_image_coords(QPointF(400.0, 300.0))
    assert c200 is not None
    assert abs(c200[0] - 200.0) < 1.0 and abs(c200[1] - 100.0) < 1.0


def test_viewer_all_six_display_modes_and_mask_overlay_paint() -> None:
    app = _ensure_offscreen_app()
    viewer = ViewerWidget()
    viewer.resize(320, 200)
    viewer.show()
    img = QImage(160, 90, QImage.Format.Format_RGB888)
    img.fill(80)
    mask = np.zeros((90, 160), dtype=np.uint8)
    mask[20:70, 40:120] = 255

    viewer.set_frame(0, img, mask_u8=mask)
    viewer.set_prompts([(80.0, 45.0, 1), (10.0, 10.0, 0)], (40.0, 20.0, 120.0, 70.0))

    seen: list[str] = [viewer.display_mode]
    viewer.repaint()
    for _ in range(len(DISPLAY_MODES) - 1):
        seen.append(viewer.cycle_display_mode())
        viewer.repaint()
    app.processEvents()

    assert set(seen) == set(DISPLAY_MODES)
    paint_limit = float(os.environ.get("STRIDIT_VIEWER_PAINT_MS", "33.0"))
    assert viewer.last_paint_ms < paint_limit
    viewer.close()


def test_mask_state_strip_renders_all_states_and_scene_cuts() -> None:
    app = _ensure_offscreen_app()
    strip = MaskStateStrip()
    strip.resize(400, 10)
    strip.set_total_frames(100)
    strip.set_range(10, 80)
    strip.set_frame_states({10: "locked", 11: "ai", 12: "lost"})
    strip.set_scene_cuts([50])
    strip.show()
    strip.repaint()
    app.processEvents()
    strip.close()


def test_tools_panel_default_checked_style_and_hint() -> None:
    _ensure_offscreen_app()
    panel = ToolsPanel()
    assert panel.point_btn.isChecked() is True
    assert ":checked" in panel.point_btn.styleSheet()
    assert ":checked" in panel.brush_btn.styleSheet()
    assert ":checked" in panel.eraser_btn.styleSheet()
    assert (
        "Point (+/−): L-click/drag = Add · R-click/drag = Remove" in panel.click_hint_label.text()
    )
    panel.close()


def test_viewer_left_right_click_labels_by_tool_mode() -> None:
    _ensure_offscreen_app()
    viewer = ViewerWidget()
    viewer.resize(400, 200)
    img = QImage(400, 200, QImage.Format.Format_RGB888)
    img.fill(0)
    viewer.set_frame(0, img)

    emitted: list[tuple[float, float, int]] = []
    viewer.point_prompted.connect(lambda x, y, lbl: emitted.append((x, y, lbl)))

    pos = QPointF(200.0, 100.0)
    left_press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    left_rel = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        pos,
        pos,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    right_press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        pos,
        pos,
        Qt.MouseButton.RightButton,
        Qt.MouseButton.RightButton,
        Qt.KeyboardModifier.NoModifier,
    )
    right_rel = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        pos,
        pos,
        Qt.MouseButton.RightButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )

    viewer.set_tool_mode("point")
    viewer.mousePressEvent(left_press)
    viewer.mouseReleaseEvent(left_rel)
    viewer.mousePressEvent(right_press)
    viewer.mouseReleaseEvent(right_rel)
    assert [lbl for _, _, lbl in emitted] == [1, 0]
    viewer.close()


def test_timeout_error_maps_to_friendly_message() -> None:
    err = exception_to_vmt_error(TimeoutError())
    assert isinstance(err, InternalError)
    msg = format_error_for_user(err)
    assert "TimeoutError" not in msg
    assert "timed out" in msg.lower()


def test_viewer_prompt_markers_are_per_frame() -> None:
    _ensure_offscreen_app()
    viewer = ViewerWidget()
    img = QImage(400, 200, QImage.Format.Format_RGB888)
    img.fill(0)

    def _box() -> tuple[float, float, float, float] | None:
        return viewer._box

    viewer.set_frame(0, img)
    viewer.set_prompts([(100.0, 100.0, 1)], (50.0, 50.0, 150.0, 150.0), frame_index=0)
    assert len(viewer._points) == 1
    assert _box() == (50.0, 50.0, 150.0, 150.0)

    # Switching to frame 5 clears stale markers from frame 0
    viewer.set_frame(5, img)
    assert len(viewer._points) == 0
    assert _box() is None

    # Switching back to frame 0 with frame_index=0 restores markers
    viewer.set_frame(0, img)
    viewer.set_prompts([(100.0, 100.0, 1)], (50.0, 50.0, 150.0, 150.0), frame_index=0)
    assert viewer._prompt_frame_index == 0
    viewer.close()


def test_viewer_touchpad_pan_pinch_and_mouse_ctrl_wheel() -> None:
    _ensure_offscreen_app()
    viewer = ViewerWidget()
    viewer.resize(800, 600)
    img = QImage(400, 300, QImage.Format.Format_RGB888)
    img.fill(0)
    viewer.set_frame(0, img)
    viewer.zoom_100()
    pos = QPointF(400.0, 300.0)

    # 1. Plain wheel / two-finger touchpad scroll pans the canvas
    pan_ev = QWheelEvent(
        pos,
        pos,
        QPoint(-15, 25),
        QPoint(-60, 100),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
    )
    viewer.wheelEvent(pan_ev)
    assert pan_ev.isAccepted()
    assert viewer._pan_offset.x() == -15.0
    assert viewer._pan_offset.y() == 25.0
    assert abs(viewer.effective_zoom - 1.0) < 1e-6

    # Shift + vertical wheel pans horizontally
    shift_ev = QWheelEvent(
        pos,
        pos,
        QPoint(0, 0),
        QPoint(0, 50),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ShiftModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    viewer.wheelEvent(shift_ev)
    assert viewer._pan_offset.x() == 5.0  # -15 + 50 * 0.4

    # 2. NativeGesture pinch: outward (value > 0) zooms OUT; inward (value < 0) zooms IN
    dev = QPointingDevice.primaryPointingDevice()
    z0 = viewer.effective_zoom
    pinch_out = QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture,
        dev,
        2,
        pos,
        pos,
        pos,
        0.2,
        QPointF(0.0, 0.0),
    )
    assert viewer.event(pinch_out) is True
    assert viewer.effective_zoom < z0

    z1 = viewer.effective_zoom
    pinch_in = QNativeGestureEvent(
        Qt.NativeGestureType.ZoomNativeGesture,
        dev,
        2,
        pos,
        pos,
        pos,
        -0.2,
        QPointF(0.0, 0.0),
    )
    assert viewer.event(pinch_in) is True
    assert viewer.effective_zoom > z1

    # 3. Synthesized Precision Touchpad Ctrl+Wheel: outward (+delta) zooms OUT, inward zooms IN
    touch_dev = QPointingDevice(
        "touchpad",
        99,
        QInputDevice.DeviceType.TouchPad,
        QPointingDevice.PointerType.Finger,
        QInputDevice.Capability.Position,
        2,
        0,
    )
    z2 = viewer.effective_zoom
    tp_out = QWheelEvent(
        pos,
        pos,
        QPoint(0, 0),
        QPoint(0, 60),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
        Qt.MouseEventSource.MouseEventSynthesizedBySystem,
        touch_dev,
    )
    viewer.wheelEvent(tp_out)
    assert viewer.effective_zoom < z2

    z3 = viewer.effective_zoom
    tp_in = QWheelEvent(
        pos,
        pos,
        QPoint(0, 0),
        QPoint(0, -60),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.ScrollUpdate,
        False,
        Qt.MouseEventSource.MouseEventSynthesizedBySystem,
        touch_dev,
    )
    viewer.wheelEvent(tp_in)
    assert viewer.effective_zoom > z3

    # 4. Physical mouse Ctrl+Wheel (±120): standard +delta zooms IN, -delta zooms OUT
    z4 = viewer.effective_zoom
    mouse_in = QWheelEvent(
        pos,
        pos,
        QPoint(0, 0),
        QPoint(0, 120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    viewer.wheelEvent(mouse_in)
    assert viewer.effective_zoom > z4

    z5 = viewer.effective_zoom
    mouse_out = QWheelEvent(
        pos,
        pos,
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    viewer.wheelEvent(mouse_out)
    assert viewer.effective_zoom < z5
    viewer.close()
