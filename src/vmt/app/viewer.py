"""Proxy/full-frame Qt viewer widget with zoom, pan, and display modes (M1-08, P-06, NFR-P3)."""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

DISPLAY_MODES: tuple[str, ...] = ("fill", "outline", "matte", "green", "checkerboard")
MIN_ZOOM = 0.25
MAX_ZOOM = 8.0


class ViewerWidget(QWidget):
    """Aspect-preserving ``QImage`` video viewer (P-06 settled on QImage per E-M12)."""

    zoom_changed = Signal(float)
    display_mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._image: QImage | None = None
        self._current_index: int = -1
        self._fit_mode: bool = True
        self._zoom: float = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._panning: bool = False
        self._last_mouse_pos = QPointF(0.0, 0.0)
        self._space_held: bool = False
        self._display_mode_idx: int = 0

        self.paint_count: int = 0
        self.last_paint_ms: float = 0.0

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def display_mode(self) -> str:
        return DISPLAY_MODES[self._display_mode_idx]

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

    def set_space_pan(self, active: bool) -> None:
        self._space_held = active

    def set_frame(self, index: int, image: QImage) -> None:
        """Display ``image`` for frame ``index`` and schedule a repaint."""
        self._current_index = index
        self._image = image
        self.update()

    def clear(self) -> None:
        """Reset viewer to the empty placeholder state."""
        self._image = None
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
                # 100% zoom: pixel-exact nearest-neighbor draw
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            else:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.drawImage(dst, self._image)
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
        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_held
        ):
            self._panning = True
            self._last_mouse_pos = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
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
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)
