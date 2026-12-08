"""Proxy/full-frame Qt viewer widget with mask overlay, zoom/pan, and prompt input.

Satisfies M1-08, M3-07, M3-11, P-06, NFR-P3, and docs/07 §3.
"""

from __future__ import annotations

import math
import time
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from vmt.pipeline.mask_edit import (
    DirtyRoi,
    apply_brush_segment,
    make_brush_stamp,
    sample_stroke_prompt_points,
)

DISPLAY_MODES: tuple[str, ...] = (
    "fill",
    "outline",
    "matte",
    "green",
    "checkerboard",
    "source",
)
ToolMode = Literal["point", "box", "brush", "eraser", "pan"]
MIN_ZOOM = 0.25
MAX_ZOOM = 8.0


def _qimage_to_rgb_array(image: QImage) -> NDArray[np.uint8]:
    rgb_img = image.convertToFormat(QImage.Format.Format_RGB888)
    w, h = rgb_img.width(), rgb_img.height()
    bpl = rgb_img.bytesPerLine()
    ptr = rgb_img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8, count=h * bpl).reshape((h, bpl))
    return np.ascontiguousarray(arr[:, : w * 3].reshape((h, w, 3)))


def _compose_overlay_image(
    base_image: QImage,
    mask_u8: NDArray[np.uint8] | None,
    mode: str,
) -> QImage:
    """Build cached composited QImage for ``mode`` off the paint hot-path."""
    if mask_u8 is None or mode == "source":
        return base_image

    rgb = _qimage_to_rgb_array(base_image)
    h, w, _ = rgb.shape
    mask = mask_u8
    if mask.shape != (h, w):
        mask = np.ascontiguousarray(
            cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
        )

    if mode == "matte":
        out_matte = np.ascontiguousarray(np.repeat(mask[:, :, None], 3, axis=2), dtype=np.uint8)
        return QImage(out_matte.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    if mode == "fill":
        out = rgb.copy()
        full_fg = mask == 255
        if np.any(full_fg):
            tint_u16 = np.array([235, 55, 55], dtype=np.uint16)
            out[full_fg] = (
                (out[full_fg].astype(np.uint16) * np.uint16(141) + tint_u16 * np.uint16(115)) >> 8
            ).astype(np.uint8)
        semi = (mask > 0) & (mask < 255)
        if np.any(semi):
            tint_u16 = np.array([235, 55, 55], dtype=np.uint16)
            w_t = (mask[semi].astype(np.uint16)[:, None] * np.uint16(115)) // np.uint16(255)
            w_bg = np.uint16(256) - w_t
            out[semi] = ((out[semi].astype(np.uint16) * w_bg + tint_u16 * w_t) >> 8).astype(
                np.uint8
            )
        return QImage(out.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    if mode == "outline":
        out = rgb.copy()
        fg = mask > 127
        fg_u8 = (fg.astype(np.uint8)) * 255
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(fg_u8, kernel, iterations=1)
        edge = (fg_u8 > 0) & (eroded == 0)
        out[edge] = np.array([255, 220, 60], dtype=np.uint8)
        return QImage(out.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    if mode == "green":
        out = np.empty_like(rgb)
        out[:, :] = np.array([0, 177, 64], dtype=np.uint8)
        full_fg = mask == 255
        if np.any(full_fg):
            out[full_fg] = rgb[full_fg]
        semi = (mask > 0) & (mask < 255)
        if np.any(semi):
            green_u16 = np.array([0, 177, 64], dtype=np.uint16)
            a_u16 = mask[semi].astype(np.uint16)[:, None]
            inv_u16 = np.uint16(255) - a_u16
            out[semi] = (
                (rgb[semi].astype(np.uint16) * a_u16 + green_u16 * inv_u16 + np.uint16(127))
                // np.uint16(255)
            ).astype(np.uint8)
        return QImage(out.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    if mode == "checkerboard":
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = mask
        return QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()

    return base_image


class ViewerWidget(QWidget):
    """Aspect-preserving ``QImage`` video viewer with mask overlay and prompt capture."""

    zoom_changed = Signal(float)
    display_mode_changed = Signal(str)
    point_prompted = Signal(float, float, int)  # (x, y, label: 1=pos, 0=neg)
    prompt_stroke_finished = Signal(object, int)  # (list[(x, y)], label)
    box_prompted = Signal(float, float, float, float)  # (x0, y0, x1, y1)
    brush_stroke_started = Signal()
    brush_stroke_finished = Signal(object, object)  # (mask_u8 copy, dirty_roi)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._image: QImage | None = None
        self._mask_u8: NDArray[np.uint8] | None = None
        self._composited: QImage | None = None
        self._current_index: int = -1
        self._fit_mode: bool = True
        self._zoom: float = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._panning: bool = False
        self._last_mouse_pos = QPointF(0.0, 0.0)
        self._space_held: bool = False
        self._display_mode_idx: int = 0
        self._tool_mode: ToolMode = "point"

        self._points: list[tuple[float, float, int]] = []
        self._box: tuple[float, float, float, float] | None = None
        self._prompt_frame_index: int = -1
        self._box_drag_start: tuple[float, float] | None = None
        self._box_drag_cur: tuple[float, float] | None = None

        self._prompt_stroke_pts: list[tuple[float, float]] = []
        self._prompt_stroke_label: int = 1

        self._brush_size: int = 24
        self._brush_hardness: float = 0.8
        self._hover_image_pos: tuple[float, float] | None = None
        self._brush_last_pt: tuple[float, float] | None = None
        self._brush_dirty_roi: DirtyRoi | None = None
        self._active_stamp: NDArray[np.float32] | None = None

        self.paint_count: int = 0
        self.last_paint_ms: float = 0.0

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def display_mode(self) -> str:
        return DISPLAY_MODES[self._display_mode_idx]

    @property
    def tool_mode(self) -> ToolMode:
        return self._tool_mode

    @property
    def effective_zoom(self) -> float:
        if self._image is None or self._image.isNull():
            return 1.0
        if self._fit_mode:
            iw = max(1, self._image.width())
            ih = max(1, self._image.height())
            return min(self.width() / iw, self.height() / ih)
        return self._zoom

    @property
    def has_frame(self) -> bool:
        return self._image is not None and not self._image.isNull()

    def set_tool_mode(self, mode: ToolMode) -> None:
        self._tool_mode = mode
        self._box_drag_start = None
        self._box_drag_cur = None
        self._prompt_stroke_pts = []
        self._brush_last_pt = None
        self._brush_dirty_roi = None
        self._active_stamp = None
        self.update()

    def set_brush_size(self, size: int) -> None:
        self._brush_size = max(4, min(120, int(size)))
        self.update()

    def set_brush_hardness(self, hardness_pct: int) -> None:
        self._brush_hardness = max(0.0, min(1.0, float(hardness_pct) / 100.0))

    def set_space_pan(self, active: bool) -> None:
        self._space_held = active

    def _rebuild_composite(self) -> None:
        if self._image is None or self._image.isNull():
            self._composited = None
            return
        self._composited = _compose_overlay_image(self._image, self._mask_u8, self.display_mode)

    def set_frame(
        self,
        index: int,
        image: QImage,
        *,
        mask_u8: NDArray[np.uint8] | None = None,
    ) -> None:
        """Display ``image`` (and optional ``mask_u8``) for frame ``index``."""
        if self._prompt_frame_index != index:
            self._points = []
            self._box = None
            self._prompt_frame_index = index
        self._current_index = index
        self._image = image
        self._mask_u8 = mask_u8
        self._rebuild_composite()
        self.update()

    def set_mask(self, mask_u8: NDArray[np.uint8] | None) -> None:
        """Update only the mask overlay on the currently displayed frame."""
        self._mask_u8 = mask_u8.copy() if mask_u8 is not None else None
        self._rebuild_composite()
        self.update()

    def set_prompts(
        self,
        points: list[tuple[float, float, int]],
        box: tuple[float, float, float, float] | None = None,
        *,
        frame_index: int | None = None,
    ) -> None:
        """Update visible point/box prompt markers in proxy-image coordinates."""
        self._points = list(points)
        self._box = box
        self._prompt_frame_index = self._current_index if frame_index is None else frame_index
        self.update()

    def clear(self) -> None:
        """Reset viewer to the empty placeholder state."""
        self._image = None
        self._mask_u8 = None
        self._composited = None
        self._points = []
        self._box = None
        self._prompt_frame_index = -1
        self._current_index = -1
        self._fit_mode = True
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.update()

    def fit_to_view(self) -> None:
        self._fit_mode = True
        self._pan_offset = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self.effective_zoom)
        self.update()

    def zoom_100(self) -> None:
        self._fit_mode = False
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def set_zoom(self, factor: float) -> None:
        clamped = max(MIN_ZOOM, min(MAX_ZOOM, factor))
        self._fit_mode = False
        self._zoom = clamped
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_by(self, multiplier: float) -> None:
        self.set_zoom(self.effective_zoom * multiplier)

    def cycle_display_mode(self) -> str:
        self._display_mode_idx = (self._display_mode_idx + 1) % len(DISPLAY_MODES)
        mode = self.display_mode
        self._rebuild_composite()
        self.display_mode_changed.emit(mode)
        self.update()
        return mode

    def target_rect(self) -> QRectF:
        """Compute aspect-ratio-preserving destination rectangle in widget coordinates."""
        if self._image is None or self._image.isNull():
            return QRectF()
        scale = self.effective_zoom
        dw = self._image.width() * scale
        dh = self._image.height() * scale
        cx = (self.width() - dw) * 0.5 + self._pan_offset.x()
        cy = (self.height() - dh) * 0.5 + self._pan_offset.y()
        return QRectF(cx, cy, dw, dh)

    def widget_to_image_coords(self, pos: QPointF) -> tuple[float, float] | None:
        """Map widget coordinates to proxy-image pixel coordinates, or ``None`` if outside."""
        if self._image is None or self._image.isNull():
            return None
        dst = self.target_rect()
        if dst.width() <= 0.0 or dst.height() <= 0.0:
            return None
        if not dst.contains(pos):
            return None
        ix = ((pos.x() - dst.x()) / dst.width()) * self._image.width()
        iy = ((pos.y() - dst.y()) / dst.height()) * self._image.height()
        ix = max(0.0, min(float(self._image.width() - 1), ix))
        iy = max(0.0, min(float(self._image.height() - 1), iy))
        return ix, iy

    def _image_to_widget_point(self, ix: float, iy: float, dst: QRectF) -> QPointF:
        assert self._image is not None
        wx = dst.x() + (ix / max(1, self._image.width())) * dst.width()
        wy = dst.y() + (iy / max(1, self._image.height())) * dst.height()
        return QPointF(wx, wy)

    def _draw_checkerboard(self, painter: QPainter, rect: QRectF, tile: int = 16) -> None:
        c1 = QColor(34, 34, 38)
        c2 = QColor(44, 44, 50)
        painter.fillRect(rect, c1)
        left = int(rect.left())
        top = int(rect.top())
        right = int(rect.right()) + 1
        bottom = int(rect.bottom()) + 1
        for y in range(top, bottom, tile):
            row = (y - top) // tile
            for x in range(left, right, tile):
                col = (x - left) // tile
                if (row + col) % 2 == 1:
                    painter.fillRect(x, y, tile, tile, c2)

    def paintEvent(self, event: QPaintEvent) -> None:
        t0 = time.perf_counter()
        painter = QPainter(self)
        try:
            full_rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
            if self._image is None or self._image.isNull():
                self._draw_checkerboard(painter, full_rect, tile=20)
                painter.setPen(QColor(185, 185, 195))
                painter.drawText(
                    full_rect,
                    Qt.AlignmentFlag.AlignCenter,
                    "Open a video (Ctrl+O) or drop a file here.",
                )
                return

            if self.display_mode == "green":
                painter.fillRect(full_rect, QColor(0, 177, 64))
            elif self.display_mode == "checkerboard":
                self._draw_checkerboard(painter, full_rect, tile=16)
            else:
                painter.fillRect(full_rect, QColor(18, 18, 22))

            dst = self.target_rect()
            if not self._fit_mode and abs(self._zoom - 1.0) < 1e-6:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            else:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            img_to_draw = self._composited if self._composited is not None else self._image
            painter.drawImage(dst, img_to_draw)

            # Draw active box prompt or live drag box
            prompts_match = self._prompt_frame_index == self._current_index
            active_box = self._box if prompts_match else None
            if self._box_drag_start is not None and self._box_drag_cur is not None:
                x0, y0 = self._box_drag_start
                x1, y1 = self._box_drag_cur
                active_box = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

            if active_box is not None:
                p0 = self._image_to_widget_point(active_box[0], active_box[1], dst)
                p1 = self._image_to_widget_point(active_box[2], active_box[3], dst)
                pen = QPen(QColor(250, 210, 60), 2, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawRect(QRectF(p0, p1))

            # Draw active disappearing prompt stroke while dragging
            if len(self._prompt_stroke_pts) >= 2:
                s_col = (
                    QColor(65, 220, 110) if self._prompt_stroke_label == 1 else QColor(235, 70, 70)
                )
                painter.setPen(QPen(s_col, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                for idx in range(len(self._prompt_stroke_pts) - 1):
                    p0 = self._image_to_widget_point(
                        self._prompt_stroke_pts[idx][0],
                        self._prompt_stroke_pts[idx][1],
                        dst,
                    )
                    p1 = self._image_to_widget_point(
                        self._prompt_stroke_pts[idx + 1][0],
                        self._prompt_stroke_pts[idx + 1][1],
                        dst,
                    )
                    painter.drawLine(p0, p1)

            # Draw point prompts only for the currently displayed frame
            if prompts_match:
                for px, py, lbl in self._points:
                    wp = self._image_to_widget_point(px, py, dst)
                    color = QColor(65, 220, 110) if lbl == 1 else QColor(235, 70, 70)
                    painter.setPen(QPen(QColor(15, 15, 15), 2))
                    painter.setBrush(color)
                    painter.drawEllipse(wp, 5.0, 5.0)

            # Draw zoom-scaled brush cursor when Brush or Eraser is active
            if (
                self._tool_mode in ("brush", "eraser")
                and self._hover_image_pos is not None
                and not self._panning
            ):
                wp = self._image_to_widget_point(
                    self._hover_image_pos[0], self._hover_image_pos[1], dst
                )
                r_widget = (self._brush_size * 0.5) * self.effective_zoom
                c_col = (
                    QColor(80, 230, 130, 220)
                    if self._tool_mode == "brush"
                    else QColor(245, 95, 95, 220)
                )
                painter.setPen(QPen(c_col, 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(wp, max(2.0, r_widget), max(2.0, r_widget))
        finally:
            painter.end()
            self.paint_count += 1
            self.last_paint_ms = (time.perf_counter() - t0) * 1000.0

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        self.zoom_by(factor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            event.button() == Qt.MouseButton.MiddleButton
            or (event.button() == Qt.MouseButton.LeftButton and self._space_held)
            or (event.button() == Qt.MouseButton.LeftButton and self._tool_mode == "pan")
        ):
            self._panning = True
            self._last_mouse_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if self.has_frame:
            coords = self.widget_to_image_coords(event.position())
            if coords is not None:
                ix, iy = coords
                if self._tool_mode in ("brush", "eraser") and (
                    event.button() == Qt.MouseButton.LeftButton
                ):
                    assert self._image is not None
                    self.brush_stroke_started.emit()
                    if self._mask_u8 is None:
                        self._mask_u8 = np.zeros(
                            (self._image.height(), self._image.width()), dtype=np.uint8
                        )
                    radius = self._brush_size * 0.5
                    self._active_stamp = make_brush_stamp(radius, self._brush_hardness)
                    self._brush_last_pt = (ix, iy)
                    self._hover_image_pos = (ix, iy)
                    self._brush_dirty_roi = apply_brush_segment(
                        self._mask_u8,
                        (ix, iy),
                        (ix, iy),
                        radius=radius,
                        hardness=self._brush_hardness,
                        erase=(self._tool_mode == "eraser"),
                        stamp=self._active_stamp,
                    )
                    self._rebuild_composite()
                    self.update()
                    event.accept()
                    return
                if self._tool_mode == "point" and event.button() in (
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.RightButton,
                ):
                    alt_held = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
                    label = 0 if (event.button() == Qt.MouseButton.RightButton or alt_held) else 1
                    self._prompt_stroke_pts = [(ix, iy)]
                    self._prompt_stroke_label = label
                    self.update()
                    event.accept()
                    return
                if event.button() == Qt.MouseButton.LeftButton and self._tool_mode == "box":
                    self._box_drag_start = (ix, iy)
                    self._box_drag_cur = (ix, iy)
                    self.update()
                    event.accept()
                    return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._last_mouse_pos
            self._last_mouse_pos = event.position()
            self._fit_mode = False
            self._pan_offset += delta
            self.update()
            event.accept()
            return
        coords = self.widget_to_image_coords(event.position()) if self.has_frame else None
        if self._brush_last_pt is not None and coords is not None and self._mask_u8 is not None:
            ix, iy = coords
            self._hover_image_pos = (ix, iy)
            seg_roi = apply_brush_segment(
                self._mask_u8,
                self._brush_last_pt,
                (ix, iy),
                radius=self._brush_size * 0.5,
                hardness=self._brush_hardness,
                erase=(self._tool_mode == "eraser"),
                stamp=self._active_stamp,
            )
            if seg_roi is not None:
                if self._brush_dirty_roi is None:
                    self._brush_dirty_roi = seg_roi
                else:
                    a = self._brush_dirty_roi
                    self._brush_dirty_roi = (
                        min(a[0], seg_roi[0]),
                        min(a[1], seg_roi[1]),
                        max(a[2], seg_roi[2]),
                        max(a[3], seg_roi[3]),
                    )
            self._brush_last_pt = (ix, iy)
            self._rebuild_composite()
            self.update()
            event.accept()
            return
        if self._prompt_stroke_pts and coords is not None:
            self._prompt_stroke_pts.append(coords)
            self.update()
            event.accept()
            return
        if self._box_drag_start is not None:
            if coords is not None:
                self._box_drag_cur = coords
                self.update()
            event.accept()
            return
        if self._tool_mode in ("brush", "eraser") and coords is not None:
            self._hover_image_pos = coords
            self.update()
        elif self._hover_image_pos is not None:
            self._hover_image_pos = None
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if self._hover_image_pos is not None:
            self._hover_image_pos = None
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.unsetCursor()
            event.accept()
            return
        if self._brush_last_pt is not None and event.button() == Qt.MouseButton.LeftButton:
            self._brush_last_pt = None
            self._active_stamp = None
            roi = self._brush_dirty_roi
            self._brush_dirty_roi = None
            if self._mask_u8 is not None and roi is not None:
                self.brush_stroke_finished.emit(self._mask_u8.copy(), roi)
            self.update()
            event.accept()
            return
        if self._prompt_stroke_pts and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.RightButton,
        ):
            pts = list(self._prompt_stroke_pts)
            label = self._prompt_stroke_label
            # Immediately clear/hide the temporary stroke on release
            self._prompt_stroke_pts = []
            self.update()

            total_len = sum(
                math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                for i in range(len(pts) - 1)
            )
            if total_len < 6.0:
                self.point_prompted.emit(pts[0][0], pts[0][1], label)
            else:
                sampled = sample_stroke_prompt_points(pts)
                self.prompt_stroke_finished.emit(sampled, label)
            event.accept()
            return
        if self._box_drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            x0, y0 = self._box_drag_start
            x1, y1 = self._box_drag_cur if self._box_drag_cur is not None else (x0, y0)
            self._box_drag_start = None
            self._box_drag_cur = None
            if abs(x1 - x0) >= 4.0 and abs(y1 - y0) >= 4.0:
                self.box_prompted.emit(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)
