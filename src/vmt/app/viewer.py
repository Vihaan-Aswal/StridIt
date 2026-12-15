"""Proxy/full-frame Qt viewer widget with mask overlay, zoom/pan, and prompt input.

Satisfies M1-08, M3-07, M3-11, P-06, NFR-P3, and docs/07 §3.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from vmt.pipeline.compositing import (
    EdgeSettings,
    apply_edge_finishing_u8,
    estimate_foreground_rgb,
)
from vmt.pipeline.mask_edit import (
    DirtyRoi,
    apply_brush_segment,
    make_brush_stamp,
    sample_stroke_prompt_points,
)
from vmt.pipeline.project import SubjectLayer, resolve_active_obj_id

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


def _compose_overlay_region(
    rgb: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    mode: str,
    out_buf: NDArray[np.uint8],
    roi: DirtyRoi | None = None,
    tint_rgb: tuple[int, int, int] = (235, 55, 55),
) -> None:
    """Composite ``rgb`` + ``mask`` into ``out_buf`` in-place, restricted to ``roi`` (v0.2-B)."""
    h, w, _ = rgb.shape
    if roi is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0 = max(0, min(w, int(roi[0])))
        y0 = max(0, min(h, int(roi[1])))
        x1 = max(x0, min(w, int(roi[2])))
        y1 = max(y0, min(h, int(roi[3])))
        if x1 <= x0 or y1 <= y0:
            return

    sub_rgb = rgb[y0:y1, x0:x1]
    sub_mask = mask[y0:y1, x0:x1]
    sub_out = out_buf[y0:y1, x0:x1]

    if mode == "matte":
        sub_out[:, :, 0] = sub_mask
        sub_out[:, :, 1] = sub_mask
        sub_out[:, :, 2] = sub_mask
        return

    if mode == "fill":
        sub_out[:] = sub_rgb
        full_fg = sub_mask == 255
        if np.any(full_fg):
            tint_u16 = np.array(tint_rgb, dtype=np.uint16)
            if sub_out.flags.c_contiguous:
                # LUT form of the per-element blend below (identical integer
                # math per pixel); explicit indices avoid boolean-index
                # gather/scatter over the full frame on the GUI thread.
                lut = (
                    (
                        np.arange(256, dtype=np.uint16)[:, None] * np.uint16(141)
                        + tint_u16[None, :] * np.uint16(115)
                    )
                    >> 8
                ).astype(np.uint8)
                flat = sub_out.reshape(-1, 3)
                idx = np.flatnonzero(full_fg.ravel())
                vals = flat[idx]
                flat[idx] = np.stack(
                    [lut[vals[:, 0], 0], lut[vals[:, 1], 1], lut[vals[:, 2], 2]], axis=1
                )
            else:
                sub_out[full_fg] = (
                    (
                        sub_out[full_fg].astype(np.uint16) * np.uint16(141)
                        + tint_u16 * np.uint16(115)
                    )
                    >> 8
                ).astype(np.uint8)
        semi = (sub_mask > 0) & (sub_mask < 255)
        if np.any(semi):
            tint_u16 = np.array(tint_rgb, dtype=np.uint16)
            w_t = (sub_mask[semi].astype(np.uint16)[:, None] * np.uint16(115)) // np.uint16(255)
            w_bg = np.uint16(256) - w_t
            sub_out[semi] = ((sub_out[semi].astype(np.uint16) * w_bg + tint_u16 * w_t) >> 8).astype(
                np.uint8
            )
        return

    if mode == "outline":
        sub_out[:] = sub_rgb
        px0 = max(0, x0 - 1)
        py0 = max(0, y0 - 1)
        px1 = min(w, x1 + 1)
        py1 = min(h, y1 + 1)
        pad_mask = mask[py0:py1, px0:px1]
        fg_u8 = (pad_mask > 127).astype(np.uint8) * np.uint8(255)
        kernel = np.ones((3, 3), dtype=np.uint8)
        eroded = cv2.erode(fg_u8, kernel, iterations=1)
        edge_pad = (fg_u8 > 0) & (eroded == 0)
        dy0, dx0 = y0 - py0, x0 - px0
        edge = edge_pad[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)]
        sub_out[edge] = np.array([255, 220, 60], dtype=np.uint8)
        return

    if mode == "green":
        sub_out[:, :] = np.array([0, 177, 64], dtype=np.uint8)
        full_fg = sub_mask == 255
        if np.any(full_fg):
            sub_out[full_fg] = sub_rgb[full_fg]
        semi = (sub_mask > 0) & (sub_mask < 255)
        if np.any(semi):
            green_u16 = np.array([0, 177, 64], dtype=np.uint16)
            a_u16 = sub_mask[semi].astype(np.uint16)[:, None]
            inv_u16 = np.uint16(255) - a_u16
            sub_out[semi] = (
                (sub_rgb[semi].astype(np.uint16) * a_u16 + green_u16 * inv_u16 + np.uint16(127))
                // np.uint16(255)
            ).astype(np.uint8)
        return

    if mode == "checkerboard":
        sub_out[..., :3] = sub_rgb
        sub_out[..., 3] = sub_mask
        return


def _compose_overlay_image(
    base_image: QImage,
    mask_u8: NDArray[np.uint8] | None,
    mode: str,
    tint_rgb: tuple[int, int, int] = (235, 55, 55),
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

    if mode == "checkerboard":
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        _compose_overlay_region(rgb, mask, mode, rgba, roi=None)
        return QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()

    if mode in ("matte", "fill", "outline", "green"):
        out = np.empty((h, w, 3), dtype=np.uint8)
        _compose_overlay_region(rgb, mask, mode, out, roi=None, tint_rgb=tint_rgb)
        return QImage(out.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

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
    edit_blocked = Signal(str)  # locked-active-layer edit rejection feedback (v0.4 Stage 3C)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._image: QImage | None = None
        self._base_rgb: NDArray[np.uint8] | None = None
        self._comp_buf: NDArray[np.uint8] | None = None
        self._comp_mode: str = ""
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

        # Multi-subject view state (v0.4 Stage 3C): inactive visible layers are
        # pre-composited into a cached overlay so dirty-rect brush strokes on the
        # active layer never re-blend them per mouse event.
        self._view_layers: tuple[SubjectLayer, ...] = ()
        self._view_active_obj_id: int = 1
        self._active_color_rgb: tuple[int, int, int] = (235, 55, 55)
        self._inactive_masks: dict[int, NDArray[np.uint8]] = {}
        self._inactive_overlay: NDArray[np.uint8] | None = None
        self._inactive_cache_valid: bool = False
        self.inactive_cache_version: int = 0
        self._edit_locked: bool = False
        self._locked_layer_name: str = ""
        self.last_locked_block_message: str | None = None

        self._brush_size: int = 24
        self._brush_hardness: float = 0.8
        self._hover_image_pos: tuple[float, float] | None = None
        self._brush_last_pt: tuple[float, float] | None = None
        self._brush_dirty_roi: DirtyRoi | None = None
        self._active_stamp: NDArray[np.float32] | None = None
        self._edge_settings: EdgeSettings = EdgeSettings()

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

    def set_edge_settings(self, settings: EdgeSettings) -> None:
        """Apply non-destructive Feather/Choke/Gamma/De-fringe preview settings (v0.3-A)."""
        if settings == self._edge_settings:
            return
        self._edge_settings = settings
        self._rebuild_composite(dirty_roi=None)
        self.update()

    def set_subject_layers(self, layers: tuple[SubjectLayer, ...], active_obj_id: int) -> None:
        """Sync layer colors/active/lock; invalidates the inactive-overlay cache."""
        self._view_layers = tuple(layers)
        self._view_active_obj_id = resolve_active_obj_id(self._view_layers, active_obj_id)
        active_layer = next(
            (layer for layer in self._view_layers if layer.obj_id == self._view_active_obj_id),
            None,
        )
        if active_layer is not None:
            self._active_color_rgb = active_layer.color_rgb
            self._edit_locked = bool(active_layer.locked)
            self._locked_layer_name = active_layer.name if active_layer.locked else ""
        self._invalidate_inactive_overlay()
        self._rebuild_composite()
        self.update()

    def set_inactive_layer_masks(
        self, masks_by_obj: Mapping[int, NDArray[np.uint8] | None]
    ) -> None:
        """Set per-frame inactive visible masks (alpha or binary) and rebuild."""
        self._inactive_masks = {
            int(oid): mask for oid, mask in masks_by_obj.items() if mask is not None
        }
        self._invalidate_inactive_overlay()
        self._rebuild_composite()
        self.update()

    def set_active_layer_locked(self, locked: bool, layer_name: str = "") -> None:
        self._edit_locked = bool(locked)
        self._locked_layer_name = layer_name if locked else ""

    @property
    def active_layer_locked(self) -> bool:
        return self._edit_locked

    def _block_if_locked(self) -> bool:
        if not self._edit_locked:
            return False
        name = self._locked_layer_name or "Active layer"
        self.last_locked_block_message = f"Layer '{name}' is locked. Unlock it to edit."
        self.edit_blocked.emit(self.last_locked_block_message)
        return True

    def _invalidate_inactive_overlay(self) -> None:
        self._inactive_overlay = None
        self._inactive_cache_valid = False

    def _visible_inactive_layers(
        self,
    ) -> tuple[tuple[tuple[int, int, int], NDArray[np.uint8]], ...]:
        """``(color_rgb, mask)`` for visible non-active layers with a mask set."""
        if not self._view_layers:
            return ()
        result: list[tuple[tuple[int, int, int], NDArray[np.uint8]]] = []
        for layer in self._view_layers:
            if not layer.visible or layer.obj_id == self._view_active_obj_id:
                continue
            mask = self._inactive_masks.get(layer.obj_id)
            if mask is not None:
                result.append((layer.color_rgb, mask))
        return tuple(result)

    def _ensure_inactive_overlay(self, h: int, w: int) -> NDArray[np.uint8] | None:
        """Build (once, cached) base+inactive tint at reduced opacity for this frame."""
        if self._inactive_cache_valid and self._inactive_overlay is not None:
            return self._inactive_overlay
        if self._base_rgb is None:
            return None
        out = np.array(self._base_rgb, copy=True)
        for color_rgb, mask in self._visible_inactive_layers():
            layer_mask = mask
            if layer_mask.shape != (h, w):
                layer_mask = np.ascontiguousarray(
                    cv2.resize(layer_mask, (w, h), interpolation=cv2.INTER_LINEAR),
                    dtype=np.uint8,
                )
            # ~38% blend weight scaled by mask alpha: distinguishable, subordinate.
            weight = (layer_mask.astype(np.uint16) * np.uint16(97)) // np.uint16(255)
            inv = np.uint16(255) - weight
            tint = np.array(color_rgb, dtype=np.uint16)
            out = (
                (
                    out.astype(np.uint16) * inv[:, :, None]
                    + tint * weight[:, :, None]
                    + np.uint16(127)
                )
                // np.uint16(255)
            ).astype(np.uint8)
        self._inactive_overlay = out
        self._inactive_cache_valid = True
        self.inactive_cache_version += 1
        return out

    def _rebuild_composite(self, dirty_roi: DirtyRoi | None = None) -> None:
        if self._image is None or self._image.isNull():
            self._composited = None
            self._comp_buf = None
            self._comp_mode = ""
            self._invalidate_inactive_overlay()
            return
        mode = self.display_mode
        # Multi-layer tinting applies to fill/outline; matte/green/checkerboard/source
        # keep their single-active-layer semantics (source = untouched frame).
        has_inactive = mode in ("fill", "outline") and bool(self._visible_inactive_layers())
        if mode == "source" or (self._mask_u8 is None and not has_inactive):
            self._composited = self._image
            self._comp_buf = None
            self._comp_mode = mode
            return

        if self._base_rgb is None:
            self._base_rgb = _qimage_to_rgb_array(self._image)
        rgb = self._base_rgb
        h, w, _ = rgb.shape
        if has_inactive:
            cached = self._ensure_inactive_overlay(h, w)
            if cached is not None:
                rgb = cached
        mask = self._mask_u8 if self._mask_u8 is not None else np.zeros((h, w), dtype=np.uint8)
        if mask.shape != (h, w):
            mask = np.ascontiguousarray(
                cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR), dtype=np.uint8
            )
            dirty_roi = None

        es = self._edge_settings
        if not es.is_alpha_identity and dirty_roi is None:
            mask = apply_edge_finishing_u8(
                mask,
                feather_px=es.feather_px,
                choke_px=es.choke_px,
                gamma=es.matte_gamma,
            )
        if es.defringe_enabled and dirty_roi is None and mode in ("green", "checkerboard"):
            alpha_f32 = mask.astype(np.float32) * (1.0 / 255.0)
            rgb = estimate_foreground_rgb(rgb, alpha_f32)

        channels = 4 if mode == "checkerboard" else 3
        need_alloc = (
            self._comp_buf is None
            or self._comp_buf.shape != (h, w, channels)
            or self._comp_mode != mode
            or self._composited is None
        )
        if need_alloc:
            self._comp_buf = np.empty((h, w, channels), dtype=np.uint8)
            self._comp_mode = mode
            _compose_overlay_region(
                rgb, mask, mode, self._comp_buf, roi=None, tint_rgb=self._active_color_rgb
            )
            qfmt = QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888
            self._composited = QImage(self._comp_buf.data, w, h, w * channels, qfmt)
        else:
            assert self._comp_buf is not None
            _compose_overlay_region(
                rgb, mask, mode, self._comp_buf, roi=dirty_roi, tint_rgb=self._active_color_rgb
            )

    def set_frame(
        self,
        index: int,
        image: QImage,
        *,
        mask_u8: NDArray[np.uint8] | None = None,
        inactive_masks: Mapping[int, NDArray[np.uint8] | None] | None = None,
    ) -> None:
        """Display ``image`` (and optional ``mask_u8``) for frame ``index``.

        ``inactive_masks`` (when given) replaces the inactive-layer masks
        before the single composite rebuild, so callers never rebuild twice.
        """
        if self._prompt_frame_index != index:
            self._points = []
            self._box = None
            self._prompt_frame_index = index
        self._current_index = index
        self._image = image
        self._base_rgb = _qimage_to_rgb_array(image) if not image.isNull() else None
        self._comp_buf = None
        self._comp_mode = ""
        self._invalidate_inactive_overlay()
        if inactive_masks is not None:
            self._inactive_masks = {
                int(oid): mask for oid, mask in inactive_masks.items() if mask is not None
            }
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
        self._base_rgb = None
        self._comp_buf = None
        self._comp_mode = ""
        self._mask_u8 = None
        self._composited = None
        self._points = []
        self._box = None
        self._prompt_frame_index = -1
        self._current_index = -1
        self._inactive_masks = {}
        self._invalidate_inactive_overlay()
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

    _checker_brushes: dict[int, QBrush] = {}

    @classmethod
    def _get_checker_brush(cls, tile: int) -> QBrush:
        brush = cls._checker_brushes.get(tile)
        if brush is None:
            size = max(2, tile) * 2
            pm = QPixmap(size, size)
            pm.fill(QColor(34, 34, 38))
            p = QPainter(pm)
            try:
                c2 = QColor(44, 44, 50)
                p.fillRect(tile, 0, tile, tile, c2)
                p.fillRect(0, tile, tile, tile, c2)
            finally:
                p.end()
            brush = QBrush(pm)
            cls._checker_brushes[tile] = brush
        return brush

    def _draw_checkerboard(self, painter: QPainter, rect: QRectF, tile: int = 16) -> None:
        brush = self._get_checker_brush(tile)
        painter.save()
        try:
            painter.setBrushOrigin(rect.topLeft())
            painter.fillRect(rect, brush)
        finally:
            painter.restore()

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
                if (
                    self._tool_mode in ("brush", "eraser", "point", "box")
                    and self._block_if_locked()
                ):
                    event.accept()
                    return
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
                    self._rebuild_composite(dirty_roi=self._brush_dirty_roi)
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
            self._rebuild_composite(dirty_roi=seg_roi)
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
