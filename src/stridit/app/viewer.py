"""Proxy/full-frame Qt viewer widget with mask overlay, zoom/pan, and prompt input.

Satisfies M1-08, M3-07, M3-11, P-06, NFR-P3, and docs/07 §3.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Mapping
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QInputDevice,
    QMouseEvent,
    QNativeGestureEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from stridit.app.ui.empty_state import EmptyStateOverlay
from stridit.app.ui.motion import animate_variant
from stridit.app.ui.tokens import (
    ACCENT_PRIMARY,
    ANIM_FAST_MS,
    BG_CANVAS,
    BG_ELEVATED,
    BORDER_STRONG,
    TEXT_PRIMARY,
)
from stridit.pipeline.compositing import (
    EdgeSettings,
    apply_edge_finishing_u8,
    estimate_foreground_rgb,
)
from stridit.pipeline.mask_edit import (
    DirtyRoi,
    apply_brush_segment,
    make_brush_stamp,
    sample_stroke_prompt_points,
)
from stridit.pipeline.project import SubjectLayer, resolve_active_obj_id

DISPLAY_MODES: tuple[str, ...] = (
    "fill",
    "outline",
    "matte",
    "checkerboard",
    "green",
    "magenta",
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


_OUTLINE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_DIRTY_RECT_PAD_PX = 6


@functools.lru_cache(maxsize=32)
def _fill_overlay_lut(tint_rgb: tuple[int, int, int], w_fg: int) -> NDArray[np.uint8]:
    """Cached ``(256, 1, 3)`` integer LUT matching the exact ``>> 8`` overlay blend."""
    w_bg_full = 256 - w_fg
    tint_u16 = np.array(tint_rgb, dtype=np.uint16)
    lut = (
        (
            np.arange(256, dtype=np.uint16)[:, None] * np.uint16(w_bg_full)
            + tint_u16[None, :] * np.uint16(w_fg)
        )
        >> 8
    ).astype(np.uint8)
    return np.ascontiguousarray(lut.reshape(256, 1, 3), dtype=np.uint8)


def _compose_overlay_region(
    rgb: NDArray[np.uint8],
    mask: NDArray[np.uint8],
    mode: str,
    out_buf: NDArray[np.uint8],
    roi: DirtyRoi | None = None,
    tint_rgb: tuple[int, int, int] = (235, 55, 55),
    overlay_opacity: float = 0.45,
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
        w_fg = max(1, min(255, round(max(0.15, min(0.90, float(overlay_opacity))) * 256.0)))
        full_fg_u8 = np.where(sub_mask == 255, np.uint8(255), np.uint8(0))
        nz_full = cv2.countNonZero(full_fg_u8)
        if nz_full > 0:
            lut = _fill_overlay_lut(tint_rgb, w_fg)
            tinted = cv2.LUT(sub_rgb, lut)
            cv2.copyTo(tinted, full_fg_u8, sub_out)
        if cv2.countNonZero(sub_mask) > nz_full:
            semi = (sub_mask > 0) & (sub_mask < 255)
            tint_u16 = np.array(tint_rgb, dtype=np.uint16)
            w_t = (sub_mask[semi].astype(np.uint16)[:, None] * np.uint16(w_fg)) // np.uint16(255)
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
        eroded = cv2.erode(fg_u8, _OUTLINE_KERNEL, iterations=1)
        edge_pad = cv2.subtract(fg_u8, eroded)
        dy0, dx0 = y0 - py0, x0 - px0
        edge = edge_pad[dy0 : dy0 + (y1 - y0), dx0 : dx0 + (x1 - x0)] > 0
        sub_out[edge] = np.array([255, 220, 60], dtype=np.uint8)
        return

    if mode in ("green", "magenta"):
        bg_rgb = (0, 177, 64) if mode == "green" else (235, 35, 195)
        sub_out[:, :] = np.array(bg_rgb, dtype=np.uint8)
        full_fg = sub_mask == 255
        if np.any(full_fg):
            sub_out[full_fg] = sub_rgb[full_fg]
        semi = (sub_mask > 0) & (sub_mask < 255)
        if np.any(semi):
            bg_u16 = np.array(bg_rgb, dtype=np.uint16)
            a_u16 = sub_mask[semi].astype(np.uint16)[:, None]
            inv_u16 = np.uint16(255) - a_u16
            sub_out[semi] = (
                (sub_rgb[semi].astype(np.uint16) * a_u16 + bg_u16 * inv_u16 + np.uint16(127))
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
    overlay_opacity: float = 0.45,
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

    if mode in ("matte", "fill", "outline", "green", "magenta"):
        out = np.empty((h, w, 3), dtype=np.uint8)
        _compose_overlay_region(
            rgb, mask, mode, out, roi=None, tint_rgb=tint_rgb, overlay_opacity=overlay_opacity
        )
        return QImage(out.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()

    return base_image


class ViewerWidget(QWidget):
    """Aspect-preserving ``QImage`` video viewer with mask overlay and prompt capture."""

    zoom_changed = Signal(float)
    zoom_state_changed = Signal(float, bool)  # (effective_zoom, is_fit)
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
        self._composited_pixmap: QPixmap | None = None
        self._image_pixmap: QPixmap | None = None
        self._last_cursor_rect: QRect | None = None
        self._current_index: int = -1
        self._fit_mode: bool = True
        self._zoom: float = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._panning: bool = False
        self._last_mouse_pos = QPointF(0.0, 0.0)
        self._display_mode_idx: int = 0
        self._overlay_opacity: float = 0.45
        self._peek_original: bool = False
        self._tool_mode: ToolMode = "point"

        self._brush_hud_text: str = ""
        self._brush_hud_timer = QTimer(self)
        self._brush_hud_timer.setSingleShot(True)
        self._brush_hud_timer.timeout.connect(self._hide_brush_hud)

        self._drop_overlay_active: bool = False
        self._drop_alpha: float = 0.0
        self._show_unmasked_hint: bool = False
        self._last_emitted_zoom_state: tuple[int, bool] | None = None

        self.empty_state = EmptyStateOverlay(self)
        empty_layout = QVBoxLayout(self)
        empty_layout.setContentsMargins(0, 0, 0, 0)
        empty_layout.setSpacing(0)
        empty_layout.addWidget(self.empty_state)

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
    def overlay_opacity(self) -> float:
        return self._overlay_opacity

    def set_overlay_opacity(self, opacity: float) -> None:
        """Set fill-mode overlay opacity in [0.15, 0.90] and refresh composite."""
        clamped = max(0.15, min(0.90, float(opacity)))
        if abs(clamped - self._overlay_opacity) < 1e-4:
            return
        self._overlay_opacity = clamped
        if self.display_mode == "fill":
            self._rebuild_composite(dirty_roi=None)
            self.update()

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
        if self._tool_mode in ("brush", "eraser") and self.has_frame:
            self.show_brush_hud(self._brush_size, round(self._brush_hardness * 100))
        self.update()

    def set_brush_hardness(self, hardness_pct: int) -> None:
        self._brush_hardness = max(0.0, min(1.0, float(hardness_pct) / 100.0))
        if self._tool_mode in ("brush", "eraser") and self.has_frame:
            self.show_brush_hud(self._brush_size, round(self._brush_hardness * 100))

    def show_brush_hud(self, size_px: int, hardness_pct: int) -> None:
        """Show transient 700 ms click-through brush-size pill in paintEvent."""
        self._brush_hud_text = f"{size_px} px · {hardness_pct}%"
        self._brush_hud_timer.start(700)
        self.update()

    def _hide_brush_hud(self) -> None:
        self._brush_hud_text = ""
        self.update()

    def set_peek_original(self, active: bool) -> None:
        """Hold-\\ instant Original peek without mutating display_mode or composites."""
        flag = bool(active)
        if self._peek_original == flag:
            return
        self._peek_original = flag
        self.update()

    @property
    def is_peeking_original(self) -> bool:
        return self._peek_original

    def set_show_unmasked_hint(self, show: bool) -> None:
        """Show subtle top-canvas onboarding pill when clip is open with zero prompts/masks."""
        flag = bool(show)
        if self._show_unmasked_hint != flag:
            self._show_unmasked_hint = flag
            self.update()

    def set_drop_overlay_active(self, active: bool) -> None:
        """Animate click-through drag-and-drop scrim via paintEvent _drop_alpha."""
        flag = bool(active)
        if self._drop_overlay_active == flag:
            return
        self._drop_overlay_active = flag
        target = 1.0 if flag else 0.0
        animate_variant(
            self,
            self._drop_alpha,
            target,
            ANIM_FAST_MS,
            self._set_drop_alpha,
        )

    def _set_drop_alpha(self, val: object) -> None:
        self._drop_alpha = max(0.0, min(1.0, float(val)))  # type: ignore[arg-type]
        self.update()

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self.empty_state.setGeometry(self.rect())

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.empty_state.setGeometry(self.rect())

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

    def set_layer_view_state(
        self,
        layers: tuple[SubjectLayer, ...],
        active_obj_id: int,
        active_mask: NDArray[np.uint8] | None,
        inactive_masks: Mapping[int, NDArray[np.uint8] | None],
    ) -> None:
        """Atomically update layer metadata, active mask, and inactive masks with one rebuild."""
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
        self._inactive_masks = {
            int(oid): mask for oid, mask in inactive_masks.items() if mask is not None
        }
        self._mask_u8 = active_mask.copy() if active_mask is not None else None
        if active_mask is not None and self._show_unmasked_hint:
            self._show_unmasked_hint = False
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
            # Blend strictly inside each layer mask's tight bounding box.
            bx, by, bw, bh = cv2.boundingRect(layer_mask)
            if bw <= 0 or bh <= 0:
                continue
            sub_mask = layer_mask[by : by + bh, bx : bx + bw]
            sub_out = out[by : by + bh, bx : bx + bw]
            weight = (sub_mask.astype(np.uint16) * np.uint16(97)) // np.uint16(255)
            inv = np.uint16(255) - weight
            tint = np.array(color_rgb, dtype=np.uint16)
            out[by : by + bh, bx : bx + bw] = (
                (
                    sub_out.astype(np.uint16) * inv[:, :, None]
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
            self._composited_pixmap = None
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
            self._composited_pixmap = None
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
            bx, by, bw, bh = cv2.boundingRect(mask)
            if bw > 0 and bh > 0:
                px0, py0 = max(0, bx - 4), max(0, by - 4)
                px1, py1 = min(w, bx + bw + 4), min(h, by + bh + 4)
                alpha_roi = mask[py0:py1, px0:px1].astype(np.float32) * (1.0 / 255.0)
                rgb = rgb.copy()
                rgb[py0:py1, px0:px1] = estimate_foreground_rgb(rgb[py0:py1, px0:px1], alpha_roi)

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
                rgb,
                mask,
                mode,
                self._comp_buf,
                roi=None,
                tint_rgb=self._active_color_rgb,
                overlay_opacity=self._overlay_opacity,
            )
            qfmt = QImage.Format.Format_RGBA8888 if channels == 4 else QImage.Format.Format_RGB888
            self._composited = QImage(self._comp_buf.data, w, h, w * channels, qfmt)
        else:
            assert self._comp_buf is not None
            _compose_overlay_region(
                rgb,
                mask,
                mode,
                self._comp_buf,
                roi=dirty_roi,
                tint_rgb=self._active_color_rgb,
                overlay_opacity=self._overlay_opacity,
            )
        self._composited_pixmap = None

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
        self._base_rgb = None
        self._image_pixmap = None
        self._composited_pixmap = None
        self._invalidate_inactive_overlay()
        if inactive_masks is not None:
            self._inactive_masks = {
                int(oid): mask for oid, mask in inactive_masks.items() if mask is not None
            }
        self._mask_u8 = mask_u8
        if mask_u8 is not None and self._show_unmasked_hint:
            self._show_unmasked_hint = False
        want_empty = not self.has_frame
        if self.empty_state.isVisible() != want_empty:
            self.empty_state.setVisible(want_empty)
            if want_empty:
                self.empty_state.setGeometry(self.rect())
        self._rebuild_composite()
        self._emit_zoom_state_if_changed()
        self.update()

    def set_mask(self, mask_u8: NDArray[np.uint8] | None) -> None:
        """Update only the mask overlay on the currently displayed frame."""
        self._mask_u8 = mask_u8.copy() if mask_u8 is not None else None
        if mask_u8 is not None and self._show_unmasked_hint:
            self._show_unmasked_hint = False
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
        if (points or box is not None) and self._show_unmasked_hint:
            self._show_unmasked_hint = False
        self.update()

    def clear(self) -> None:
        """Reset viewer to the empty placeholder state."""
        self._image = None
        self._base_rgb = None
        self._comp_buf = None
        self._comp_mode = ""
        self._mask_u8 = None
        self.empty_state.setVisible(True)
        self._composited = None
        self._composited_pixmap = None
        self._image_pixmap = None
        self._last_cursor_rect = None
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

    def _emit_zoom_state_if_changed(self) -> None:
        eff = self.effective_zoom
        key = (round(eff * 100), self._fit_mode)
        if key != self._last_emitted_zoom_state:
            self._last_emitted_zoom_state = key
            self.zoom_state_changed.emit(eff, self._fit_mode)

    def fit_to_view(self) -> None:
        self._fit_mode = True
        self._pan_offset = QPointF(0.0, 0.0)
        eff = self.effective_zoom
        self.zoom_changed.emit(eff)
        self._emit_zoom_state_if_changed()
        self.update()

    def zoom_100(self) -> None:
        self._fit_mode = False
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self._emit_zoom_state_if_changed()
        self.update()

    def set_zoom(self, factor: float) -> None:
        clamped = max(MIN_ZOOM, min(MAX_ZOOM, factor))
        self._fit_mode = False
        self._zoom = clamped
        self.zoom_changed.emit(self._zoom)
        self._emit_zoom_state_if_changed()
        self.update()

    def zoom_by(self, multiplier: float) -> None:
        self.set_zoom(self.effective_zoom * multiplier)

    def set_display_mode(self, mode: str) -> str:
        if mode in DISPLAY_MODES:
            self._display_mode_idx = DISPLAY_MODES.index(mode)
            self._rebuild_composite()
            self.display_mode_changed.emit(self.display_mode)
            self.update()
        return self.display_mode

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
                painter.fillRect(full_rect, QColor(BG_CANVAS))
                if self._drop_alpha > 0.01:
                    self._paint_drop_scrim(painter, full_rect)
                return

            active_mode = "source" if self._peek_original else self.display_mode
            if active_mode == "green":
                painter.fillRect(full_rect, QColor(0, 177, 64))
            elif active_mode == "magenta":
                painter.fillRect(full_rect, QColor(235, 35, 195))
            elif active_mode == "checkerboard":
                self._draw_checkerboard(painter, full_rect, tile=16)
            else:
                painter.fillRect(full_rect, QColor(BG_CANVAS))

            dst = self.target_rect()
            if not self._fit_mode and abs(self._zoom - 1.0) < 1e-6:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            else:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

            use_raw = (
                self._peek_original or self._composited is None or self._composited is self._image
            )
            pix: QPixmap | None
            if use_raw:
                if self._image_pixmap is None:
                    self._image_pixmap = QPixmap.fromImage(self._image)
                pix = self._image_pixmap
            else:
                if self._composited_pixmap is None and self._composited is not None:
                    self._composited_pixmap = QPixmap.fromImage(self._composited)
                pix = self._composited_pixmap
            if pix is not None and not pix.isNull():
                painter.drawPixmap(dst, pix, QRectF(pix.rect()))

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
                poly = QPolygonF(
                    [self._image_to_widget_point(px, py, dst) for px, py in self._prompt_stroke_pts]
                )
                painter.drawPolyline(poly)

            # Draw zoom-independent screen-space point prompts for current frame
            if prompts_match:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                for px, py, lbl in self._points:
                    wp = self._image_to_widget_point(px, py, dst)
                    color = QColor(34, 197, 94) if lbl == 1 else QColor(239, 68, 68)
                    # Subtle dark halo
                    painter.setPen(QPen(QColor(0, 0, 0, 180), 3.0))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(wp, 5.5, 5.5)
                    # 5 px dot + 1.5 px white ring
                    painter.setPen(QPen(QColor(255, 255, 255), 1.5))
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

            # Transient click-through brush-size pill (700 ms)
            if self._brush_hud_text:
                pill_w, pill_h = 116.0, 24.0
                pill_rect = QRectF(
                    (full_rect.width() - pill_w) * 0.5,
                    12.0,
                    pill_w,
                    pill_h,
                )
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setBrush(QColor(BG_ELEVATED))
                painter.setPen(QPen(QColor(BORDER_STRONG), 1.0))
                painter.drawRoundedRect(pill_rect, 6.0, 6.0)
                painter.setPen(QColor(TEXT_PRIMARY))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self._brush_hud_text)
            elif (
                self._show_unmasked_hint
                and self._mask_u8 is None
                and not self._points
                and self._box is None
            ):
                hint_txt = "Left-click subject to track · Right-click to exclude · Press R for box"
                pill_w = min(full_rect.width() - 32.0, 420.0)
                pill_h = 26.0
                pill_rect = QRectF((full_rect.width() - pill_w) * 0.5, 12.0, pill_w, pill_h)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setBrush(QColor(38, 38, 38, 225))
                painter.setPen(QPen(QColor(BORDER_STRONG), 1.0))
                painter.drawRoundedRect(pill_rect, 6.0, 6.0)
                painter.setPen(QColor(TEXT_PRIMARY))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, hint_txt)

            # Transient click-through drag-and-drop scrim
            if self._drop_alpha > 0.01:
                self._paint_drop_scrim(painter, full_rect)
        finally:
            painter.end()
            self.paint_count += 1
            self.last_paint_ms = (time.perf_counter() - t0) * 1000.0

    def _paint_drop_scrim(self, painter: QPainter, full_rect: QRectF) -> None:
        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setOpacity(self._drop_alpha)
            painter.fillRect(full_rect, QColor(18, 18, 18, 200))
            inset = full_rect.adjusted(20.0, 20.0, -20.0, -20.0)
            painter.setPen(QPen(QColor(ACCENT_PRIMARY), 2.0, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(inset, 10.0, 10.0)
            painter.setPen(QColor(TEXT_PRIMARY))
            painter.drawText(inset, Qt.AlignmentFlag.AlignCenter, "Drop to open video or project")
        finally:
            painter.restore()

    def _zoom_at(self, factor: float, anchor: QPointF) -> None:
        if factor <= 0.0:
            return
        if self.has_frame:
            old_zoom = self.effective_zoom
            new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, old_zoom * factor))
            center = QPointF(self.width() * 0.5, self.height() * 0.5)
            rel = anchor - center - self._pan_offset
            scale_ratio = new_zoom / max(1e-6, old_zoom)
            self._fit_mode = False
            self._zoom = new_zoom
            self._pan_offset = anchor - center - rel * scale_ratio
            self.zoom_changed.emit(self._zoom)
            self._emit_zoom_state_if_changed()
            self.update()
        else:
            self.zoom_by(factor)

    def _pan_by(self, dx: float, dy: float) -> None:
        if dx == 0.0 and dy == 0.0:
            return
        if self._fit_mode:
            self._zoom = self.effective_zoom
            self._fit_mode = False
            self._emit_zoom_state_if_changed()
        self._pan_offset += QPointF(dx, dy)
        self.update()

    def event(self, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.NativeGesture
            and isinstance(event, QNativeGestureEvent)
            and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
        ):
            # Outward pinch (value > 0) zooms out; inward pinch (value < 0) zooms in.
            val = max(-0.5, min(0.5, float(event.value())))
            factor = math.exp(-val)
            self._zoom_at(factor, event.position())
            event.accept()
            return True
        return super().event(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        angle = event.angleDelta()
        pixel = event.pixelDelta()
        ctrl_held = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        is_touchpad = (
            event.deviceType() == QInputDevice.DeviceType.TouchPad
            or not pixel.isNull()
            or event.phase() != Qt.ScrollPhase.NoScrollPhase
            or (angle.y() != 0 and abs(angle.y()) < 120)
        )

        if ctrl_held:
            delta = angle.y()
            if delta == 0:
                return
            if is_touchpad:
                # Synthesized Precision Touchpad pinch: outward (+delta) zooms out,
                # inward (-delta) zooms in.
                factor = math.exp(-max(-240, min(240, delta)) / 240.0)
            else:
                factor = 1.15 if delta > 0 else (1.0 / 1.15)
            self._zoom_at(factor, event.position())
            event.accept()
            return

        if not pixel.isNull():
            dx, dy = float(pixel.x()), float(pixel.y())
        else:
            dx, dy = float(angle.x()) * 0.4, float(angle.y()) * 0.4
        if bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier) and dx == 0.0 and dy != 0.0:
            dx, dy = dy, 0.0
        self._pan_by(dx, dy)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        alt_drag = event.button() == Qt.MouseButton.LeftButton and bool(
            event.modifiers() & Qt.KeyboardModifier.AltModifier
        )
        if (
            event.button() == Qt.MouseButton.MiddleButton
            or alt_drag
            or (event.button() == Qt.MouseButton.LeftButton and self._tool_mode == "pan")
        ):
            if self._fit_mode:
                self._zoom = self.effective_zoom
                self._fit_mode = False
                self.zoom_state_changed.emit(self._zoom, False)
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

    def _cursor_widget_rect(self, img_pos: tuple[float, float] | None) -> QRect | None:
        if img_pos is None or not self.has_frame:
            return None
        dst = self.target_rect()
        wp = self._image_to_widget_point(img_pos[0], img_pos[1], dst)
        r = max(2.0, (self._brush_size * 0.5) * self.effective_zoom) + _DIRTY_RECT_PAD_PX
        return QRectF(wp.x() - r, wp.y() - r, r * 2.0, r * 2.0).toAlignedRect()

    def _roi_widget_rect(self, roi: DirtyRoi | None) -> QRect | None:
        if roi is None or not self.has_frame:
            return None
        dst = self.target_rect()
        p0 = self._image_to_widget_point(float(roi[0]), float(roi[1]), dst)
        p1 = self._image_to_widget_point(float(roi[2]), float(roi[3]), dst)
        return (
            QRectF(p0, p1)
            .normalized()
            .adjusted(
                -_DIRTY_RECT_PAD_PX,
                -_DIRTY_RECT_PAD_PX,
                _DIRTY_RECT_PAD_PX,
                _DIRTY_RECT_PAD_PX,
            )
            .toAlignedRect()
        )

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
            new_cur = self._cursor_widget_rect((ix, iy))
            dirty = self._roi_widget_rect(seg_roi)
            for part in (self._last_cursor_rect, new_cur):
                if part is not None:
                    dirty = part if dirty is None else dirty.united(part)
            self._last_cursor_rect = new_cur
            if dirty is not None:
                self.update(dirty)
            else:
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
            old_cur = self._last_cursor_rect
            self._hover_image_pos = coords
            new_cur = self._cursor_widget_rect(coords)
            self._last_cursor_rect = new_cur
            dirty = old_cur if old_cur is not None else new_cur
            if dirty is not None and new_cur is not None:
                dirty = dirty.united(new_cur)
            if dirty is not None:
                self.update(dirty)
            else:
                self.update()
        elif self._hover_image_pos is not None:
            old_cur = self._last_cursor_rect
            self._hover_image_pos = None
            self._last_cursor_rect = None
            if old_cur is not None:
                self.update(old_cur)
            else:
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
