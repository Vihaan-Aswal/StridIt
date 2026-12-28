"""Unit tests for ViewerWidget dirty-rect brush compositing & p95 latency (v0.2-B, T-P03)."""

from __future__ import annotations

import os
import time

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from stridit.app.viewer import (
    DISPLAY_MODES,
    ViewerWidget,
    _compose_overlay_image,
    _qimage_to_rgb_array,
)
from stridit.pipeline.mask_edit import apply_brush_segment, make_brush_stamp


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_dirty_rect_compositing_matches_full_frame_all_modes() -> None:
    _ensure_app()
    h, w = 180, 320
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    base_img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[40:120, 80:200] = 255
    mask[60:80, 195:205] = 128

    viewer = ViewerWidget()
    stamp = make_brush_stamp(14.0, 0.8)

    for mode_idx, mode in enumerate(DISPLAY_MODES):
        viewer._display_mode_idx = mode_idx
        m_copy = mask.copy()
        viewer.set_frame(0, base_img, mask_u8=m_copy)

        # Apply brush stroke & update only dirty_roi
        roi = apply_brush_segment(
            viewer._mask_u8,  # type: ignore[arg-type]
            (100.0, 90.0),
            (150.0, 110.0),
            radius=14.0,
            hardness=0.8,
            erase=False,
            stamp=stamp,
        )
        assert roi is not None
        viewer._rebuild_composite(dirty_roi=roi)
        assert viewer._composited is not None

        expected = _compose_overlay_image(base_img, viewer._mask_u8, mode)
        got_arr = _qimage_to_rgb_array(viewer._composited)
        exp_arr = _qimage_to_rgb_array(expected)
        assert np.array_equal(got_arr, exp_arr), f"Mismatch in display mode {mode!r}"


def test_dirty_rect_brush_drag_p95_under_8ms() -> None:
    _ensure_app()
    h, w = 720, 1280
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    base_img = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    viewer = ViewerWidget()
    viewer.set_frame(0, base_img, mask_u8=mask)
    stamp = make_brush_stamp(12.0, 0.8)

    full_area = float(w * h)
    times_ms: list[float] = []
    for i in range(60):
        x0 = 200.0 + i * 8.0
        y0 = 300.0 + (i % 5) * 4.0
        t0 = time.perf_counter()
        roi = apply_brush_segment(
            viewer._mask_u8,  # type: ignore[arg-type]
            (x0, y0),
            (x0 + 8.0, y0 + 2.0),
            radius=12.0,
            hardness=0.8,
            erase=False,
            stamp=stamp,
        )
        assert roi is not None
        rx0, ry0, rx1, ry1 = roi
        roi_area = float(max(0, rx1 - rx0) * max(0, ry1 - ry0))
        assert roi_area < 0.05 * full_area, f"Dirty ROI too large: {roi_area} >= 5% of {full_area}"
        viewer._rebuild_composite(dirty_roi=roi)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p95 = float(np.percentile(times_ms, 95))
    max_ms = float(max(times_ms))
    p95_limit = float(os.environ.get("STRIDIT_DIRTY_RECT_P95_MS", "8.0"))
    assert p95 < p95_limit, f"Brush drag dirty-rect p95 {p95:.2f} ms >= {p95_limit:.2f} ms"
    assert max_ms < 100.0, f"Brush drag stall detected: {max_ms:.2f} ms"
