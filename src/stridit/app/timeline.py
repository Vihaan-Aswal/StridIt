"""2-row studio timeline dock with unified custom-painted track widget (M1-09, FR-M06, FR-Y09)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.icons import make_icon
from stridit.app.ui.primitives import Divider, IconToolButton, JumpSlider, make_mono_font
from stridit.app.ui.tokens import (
    ACCENT_PRIMARY,
    BG_CANVAS,
    BG_ELEVATED,
    BG_SURFACE,
    BORDER_DEFAULT,
    BORDER_SUBTLE,
    SEMANTIC_DANGER,
    SEMANTIC_LOCKED,
    SEMANTIC_SUCCESS,
    SEMANTIC_WARNING,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

_COLOR_REFINED = QColor(SEMANTIC_SUCCESS)
_COLOR_LOCKED = QColor(SEMANTIC_LOCKED)
_COLOR_AI = QColor(ACCENT_PRIMARY)
_COLOR_LOST = QColor(SEMANTIC_DANGER)
_COLOR_DEFAULT = QColor(BORDER_DEFAULT)


def _format_timecode(frame_idx: int, fps: float) -> str:
    safe_fps = fps if fps > 0.0 else 24.0
    total_sec = max(0.0, frame_idx / safe_fps)
    hours = int(total_sec // 3600)
    minutes = int((total_sec % 3600) // 60)
    seconds = total_sec % 60.0
    return f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"


_RULER_STEPS: tuple[int, ...] = (
    1,
    2,
    5,
    10,
    15,
    24,
    30,
    50,
    60,
    100,
    120,
    240,
    300,
    500,
    1000,
    2000,
    5000,
)


def _compute_ruler_ticks(
    total_frames: int,
    width: float,
    zoom: float,
    view_start_norm: float,
    *,
    min_px_spacing: float = 64.0,
) -> list[tuple[int, float]]:
    """Return non-overlapping ``(frame_idx, x_px)`` ruler ticks for the visible span."""
    if total_frames <= 0 or width <= 0.0:
        return []
    safe_zoom = max(1.0, float(zoom))
    visible_span = 1.0 / safe_zoom
    px_per_frame = (width * safe_zoom) / float(total_frames)
    step = _RULER_STEPS[-1]
    for cand in _RULER_STEPS:
        if cand * px_per_frame >= min_px_spacing:
            step = cand
            break
    start_f = max(0, int(view_start_norm * total_frames))
    end_f = min(total_frames - 1, int((view_start_norm + visible_span) * total_frames) + 1)
    first = (start_f // step) * step
    ticks: list[tuple[int, float]] = []
    f = first
    while f <= end_f:
        norm = f / float(total_frames)
        x = ((norm - view_start_norm) / visible_span) * width
        if 0.0 <= x <= width:
            ticks.append((f, x))
        f += step
    return ticks


class TimelineTrackWidget(QWidget):
    """Unified custom-painted 36 px studio timeline track with ruler, hover ghost, and playhead."""

    frame_clicked = Signal(int)
    valueChanged = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(36)
        self.setMouseTracking(True)
        self._total_frames: int = 0
        self._min_val: int = 0
        self._max_val: int = 0
        self._fps: float = 24.0
        self._current_frame: int = 0
        self._in_frame: int | None = None
        self._out_frame: int | None = None
        self._states: dict[int, str] = {}
        self._state_runs: list[tuple[int, int, str]] = []
        self._dirty_frames: set[int] = set()
        self._dirty_runs: list[tuple[int, int]] = []
        self._scene_cuts: list[int] = []
        self._flagged_frames: list[int] = []
        self._zoom: float = 1.0
        self._view_start_norm: float = 0.0
        self._dragging: bool = False
        self._hover_frame: int | None = None
        self._track_cache: QPixmap | None = None
        self._cache_dirty: bool = True
        self._ruler_font = make_mono_font(7)

    def set_total_frames(self, total: int) -> None:
        self._total_frames = max(0, total)
        self._min_val = 0
        self._max_val = max(0, self._total_frames - 1)
        self._zoom = 1.0
        self._view_start_norm = 0.0
        self._cache_dirty = True
        self.update()

    # Lightweight QSlider-compatible API so timeline_bar.slider aliases self.strip directly.
    def minimum(self) -> int:
        return self._min_val

    def maximum(self) -> int:
        return self._max_val

    def setMinimum(self, val: int) -> None:
        self._min_val = int(val)

    def setMaximum(self, val: int) -> None:
        self._max_val = max(self._min_val, int(val))

    def value(self) -> int:
        return self._current_frame

    def setValue(self, val: int) -> None:
        clamped = max(self._min_val, min(self._max_val, int(val)))
        if clamped != self._current_frame:
            self._current_frame = clamped
            self.update()
            if not self.signalsBlocked():
                self.valueChanged.emit(clamped)

    def set_fps(self, fps: float) -> None:
        self._fps = fps if fps > 0.0 else 24.0

    def set_current_frame(self, idx: int) -> None:
        self._current_frame = max(0, idx)
        self.update()

    @staticmethod
    def _build_state_runs(states: dict[int, str]) -> list[tuple[int, int, str]]:
        if not states:
            return []
        runs: list[tuple[int, int, str]] = []
        it = iter(sorted(states.items()))
        start, cur_state = next(it)
        end = start
        for idx, state in it:
            if idx == end + 1 and state == cur_state:
                end = idx
            else:
                runs.append((start, end, cur_state))
                start = end = idx
                cur_state = state
        runs.append((start, end, cur_state))
        return runs

    @staticmethod
    def _build_frame_runs(frames: set[int]) -> list[tuple[int, int]]:
        if not frames:
            return []
        runs: list[tuple[int, int]] = []
        it = iter(sorted(frames))
        start = end = next(it)
        for idx in it:
            if idx == end + 1:
                end = idx
            else:
                runs.append((start, end))
                start = end = idx
        runs.append((start, end))
        return runs

    def resizeEvent(self, event: QResizeEvent) -> None:
        self._cache_dirty = True
        super().resizeEvent(event)

    def set_range(self, in_frame: int | None, out_frame: int | None) -> None:
        self._in_frame = in_frame
        self._out_frame = out_frame
        self._cache_dirty = True
        self.update()

    def set_frame_states(self, states: dict[int, str]) -> None:
        self._states = dict(states)
        self._state_runs = self._build_state_runs(self._states)
        self._cache_dirty = True
        self.update()

    def set_frame_state(self, idx: int, state: str | None) -> None:
        if state is None:
            if self._states.pop(idx, None) is None:
                return
        elif self._states.get(idx) == state:
            return
        else:
            self._states[idx] = state
        self._state_runs = self._build_state_runs(self._states)
        self._cache_dirty = True
        self.update()

    def update_frame_states(self, delta: dict[int, str]) -> None:
        if not delta:
            return
        self._states.update(delta)
        self._state_runs = self._build_state_runs(self._states)
        self._cache_dirty = True
        self.update()

    def set_dirty_matte_frames(self, frames: set[int] | list[int]) -> None:
        self._dirty_frames = set(frames)
        self._dirty_runs = self._build_frame_runs(self._dirty_frames)
        self._cache_dirty = True
        self.update()

    def set_scene_cuts(self, cuts: list[int]) -> None:
        self._scene_cuts = list(cuts)
        self._cache_dirty = True
        self.update()

    def set_flagged_frames(self, frames: list[int]) -> None:
        """Mark frames with >20% mask-area jumps as amber warning ticks (T-Q02, v0.2-C)."""
        self._flagged_frames = sorted(set(frames))
        self._cache_dirty = True
        self.update()

    def _frame_to_x(self, frame_idx: float, width: float) -> float:
        if self._total_frames <= 0:
            return 0.0
        norm = frame_idx / float(self._total_frames)
        visible_span = 1.0 / self._zoom
        return ((norm - self._view_start_norm) / visible_span) * width

    def _x_to_frame(self, x: float) -> int:
        if self._total_frames <= 0:
            return 0
        w = max(1.0, float(self.width()))
        visible_span = 1.0 / self._zoom
        norm = self._view_start_norm + (x / w) * visible_span
        idx = int(norm * self._total_frames)
        return max(0, min(self._total_frames - 1, idx))

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._total_frames <= 0:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            w = max(1.0, float(self.width()))
            cursor_frac = max(0.0, min(1.0, event.position().x() / w))
            old_span = 1.0 / self._zoom
            anchor_norm = self._view_start_norm + cursor_frac * old_span
            factor = 1.25 if delta > 0 else 0.8
            self._zoom = max(1.0, min(16.0, self._zoom * factor))
            new_span = 1.0 / self._zoom
            self._view_start_norm = max(
                0.0, min(1.0 - new_span, anchor_norm - cursor_frac * new_span)
            )
            self._cache_dirty = True
            self.update()
            event.accept()
            return
        if self._zoom > 1.0:
            step = (0.15 / self._zoom) * (-1.0 if delta > 0 else 1.0)
            max_start = 1.0 - (1.0 / self._zoom)
            self._view_start_norm = max(0.0, min(max_start, self._view_start_norm + step))
            self._cache_dirty = True
            self.update()
            event.accept()
            return
        super().wheelEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._total_frames > 0:
            self._dragging = True
            idx = self._x_to_frame(event.position().x())
            self._current_frame = idx
            self.frame_clicked.emit(idx)
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._total_frames > 0:
            idx = self._x_to_frame(event.position().x())
            if self._dragging:
                if idx != self._current_frame:
                    self._current_frame = idx
                    self.frame_clicked.emit(idx)
                    self.update()
                event.accept()
                return
            if idx != self._hover_frame:
                self._hover_frame = idx
                self.update()
                tc = _format_timecode(idx, self._fps)
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    f"Frame {idx:04d} · {tc}",
                    self,
                )
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if self._hover_frame is not None:
            self._hover_frame = None
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _render_static_cache(self, w: float, h: float) -> QPixmap:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pix = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        pix.setDevicePixelRatio(dpr)
        pix.fill(QColor(BG_CANVAS))
        p = QPainter(pix)
        try:
            p.setPen(QPen(QColor(BORDER_SUBTLE), 1.0))
            p.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))

            if self._total_frames <= 0:
                return pix

            ruler_h = 14.0
            band_y = ruler_h + 2.0
            band_h = max(10.0, h - band_y - 3.0)

            p.setFont(self._ruler_font)
            ticks = _compute_ruler_ticks(
                self._total_frames, w, self._zoom, self._view_start_norm, min_px_spacing=64.0
            )
            for f_idx, tx in ticks:
                p.setPen(QPen(QColor(BORDER_DEFAULT), 1.0))
                p.drawLine(QPoint(int(tx), 1), QPoint(int(tx), int(ruler_h)))
                if tx <= w - 28.0:
                    p.setPen(QColor(TEXT_MUTED))
                    p.drawText(
                        QRectF(tx + 3.0, 1.0, 56.0, ruler_h),
                        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                        str(f_idx),
                    )

            if self._in_frame is not None or self._out_frame is not None:
                lo = 0 if self._in_frame is None else max(0, self._in_frame)
                hi = (
                    self._total_frames - 1
                    if self._out_frame is None
                    else min(self._total_frames - 1, self._out_frame)
                )
                if lo > hi:
                    lo, hi = hi, lo
                x0 = self._frame_to_x(float(lo), w)
                x1 = self._frame_to_x(float(hi + 1), w)
                p.fillRect(
                    QRectF(x0, band_y, max(2.0, x1 - x0), band_h),
                    QColor(59, 130, 246, 45),
                )
                p.fillRect(QRectF(x0, band_y, 2.0, band_h), QColor(ACCENT_PRIMARY))
                p.fillRect(QRectF(max(x0, x1 - 2.0), band_y, 2.0, band_h), QColor(ACCENT_PRIMARY))

            frame_w = max(1.5, (w * self._zoom) / float(self._total_frames))
            for r_start, r_end, state in self._state_runs:
                if r_end < 0 or r_start >= self._total_frames:
                    continue
                cs = max(0, r_start)
                ce = min(self._total_frames - 1, r_end)
                x0 = self._frame_to_x(float(cs), w)
                x1 = self._frame_to_x(float(ce + 1), w)
                if x1 < 0.0 or x0 > w:
                    continue
                rw = max(frame_w, x1 - x0)
                color = (
                    _COLOR_REFINED
                    if state == "refined"
                    else _COLOR_LOCKED
                    if state == "locked"
                    else _COLOR_AI
                    if state == "ai"
                    else _COLOR_LOST
                    if state == "lost"
                    else _COLOR_DEFAULT
                )
                p.fillRect(QRectF(x0, band_y, rw, band_h), color)

            if self._dirty_runs:
                dirty_color = QColor(SEMANTIC_WARNING)
                stripe_h = 2.0
                stripe_y = min(h - 3.5, band_y + max(0.0, band_h - stripe_h))
                for r_start, r_end in self._dirty_runs:
                    if r_end < 0 or r_start >= self._total_frames:
                        continue
                    cs = max(0, r_start)
                    ce = min(self._total_frames - 1, r_end)
                    x0 = self._frame_to_x(float(cs), w)
                    x1 = self._frame_to_x(float(ce + 1), w)
                    if x1 < 0.0 or x0 > w:
                        continue
                    clamped_x = max(1.0, x0)
                    clamped_w = min(w - 1.0 - clamped_x, max(2.0, x1 - x0, frame_w))
                    if clamped_w > 0.0:
                        p.fillRect(QRectF(clamped_x, stripe_y, clamped_w, stripe_h), dirty_color)

            for cut_idx in self._scene_cuts:
                if 0 <= cut_idx < self._total_frames:
                    cx = self._frame_to_x(float(cut_idx), w)
                    if 0.0 <= cx <= w:
                        p.fillRect(QRectF(cx, 1.0, 1.5, h - 2.0), QColor(SEMANTIC_LOCKED))

            for flag_idx in self._flagged_frames:
                if 0 <= flag_idx < self._total_frames:
                    fx = self._frame_to_x(float(flag_idx), w)
                    if 0.0 <= fx <= w:
                        p.fillRect(
                            QRectF(fx, band_y, max(2.0, frame_w), band_h * 0.45),
                            QColor(SEMANTIC_WARNING),
                        )
        finally:
            p.end()
        return pix

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            w = float(self.width())
            h = float(self.height())
            if self._cache_dirty or self._track_cache is None:
                self._track_cache = self._render_static_cache(w, h)
                self._cache_dirty = False
            painter.drawPixmap(0, 0, self._track_cache)

            if self._total_frames <= 0:
                return

            # Subtle hover ghost playhead line
            if self._hover_frame is not None and not self._dragging:
                hx = self._frame_to_x(float(self._hover_frame) + 0.5, w)
                if 0.0 <= hx <= w:
                    painter.setPen(QPen(QColor(235, 235, 235, 95), 1.0))
                    painter.drawLine(QPoint(int(hx), 0), QPoint(int(hx), int(h)))

            # Playhead vertical line + triangle cap
            px = self._frame_to_x(float(self._current_frame) + 0.5, w)
            if -2.0 <= px <= w + 2.0:
                painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
                painter.drawLine(QPoint(int(px), 0), QPoint(int(px), int(h)))
                cap = QPolygonF(
                    [
                        QPoint(int(px) - 4, 0),
                        QPoint(int(px) + 4, 0),
                        QPoint(int(px), 6),
                    ]
                )
                painter.setBrush(QColor("#FFFFFF"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPolygon(cap)
        finally:
            painter.end()


# Backward-compatible export name for tests & callers
MaskStateStrip = TimelineTrackWidget


class TimelineWidget(QFrame):
    """2-row bottom timeline dock: unified custom track (Row 1) + transport/audio (Row 2)."""

    frame_selected = Signal(int)
    play_toggled = Signal()
    step_requested = Signal(int)
    in_clicked = Signal()
    out_clicked = Signal()
    clear_range_clicked = Signal()
    prev_flagged_clicked = Signal()
    next_flagged_clicked = Signal()
    prev_key_clicked = Signal()
    next_key_clicked = Signal()
    mask_context_menu_requested = Signal(object)
    mute_toggled = Signal(bool)
    volume_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("timelineDock")
        self.setProperty("role", "panel")
        self.setStyleSheet(
            f"QFrame#timelineDock {{ background-color: {BG_SURFACE}; border: none; "
            f"border-top: 1px solid {BORDER_SUBTLE}; border-radius: 0px; }}"
        )
        self._frame_count: int = 0
        self._fps: float = 24.0
        self._in_frame: int | None = None
        self._out_frame: int | None = None
        self._has_audio: bool = True
        self._active_layer_name: str = "Subject 1"
        self._active_layer_color: tuple[int, int, int] = (235, 55, 55)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 4)
        outer.setSpacing(4)

        # Row 1: Full-width unified TimelineTrackWidget (aliases self.slider for zero dual-bar)
        self.strip = TimelineTrackWidget(self)
        self.slider = self.strip
        self.strip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.strip.customContextMenuRequested.connect(self._on_strip_context_menu)
        self.strip.frame_clicked.connect(self._on_strip_frame_clicked)
        self.strip.valueChanged.connect(self._on_slider_changed)
        outer.addWidget(self.strip)

        # Row 2: Transport | I/O | Flag/Key Nav | Synced Slider | Layer Pill | Audio | Timecode
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        self.prev_btn = IconToolButton(
            "step-back", icon_size=14, button_size=26, tooltip="Previous frame (Left)", parent=self
        )
        self.prev_btn.setAccessibleName("Previous frame")
        self.prev_btn.clicked.connect(lambda: self.step_requested.emit(-1))

        self.play_btn = IconToolButton(
            "play", icon_size=14, button_size=28, tooltip="Play / Pause (Space)", parent=self
        )
        self.play_btn.setAccessibleName("Play or pause")
        self.play_btn.clicked.connect(self.play_toggled.emit)

        self.next_btn = IconToolButton(
            "step-forward", icon_size=14, button_size=26, tooltip="Next frame (Right)", parent=self
        )
        self.next_btn.setAccessibleName("Next frame")
        self.next_btn.clicked.connect(lambda: self.step_requested.emit(1))

        row2.addWidget(self.prev_btn)
        row2.addWidget(self.play_btn)
        row2.addWidget(self.next_btn)
        row2.addWidget(Divider(Qt.Orientation.Vertical, self))

        self.in_btn = QPushButton("In", self)
        self.in_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.in_btn.setProperty("variant", "ghost")
        self.in_btn.setFixedHeight(24)
        self.in_btn.setToolTip("Set In point (I)")
        self.in_btn.clicked.connect(self.in_clicked.emit)

        self.out_btn = QPushButton("Out", self)
        self.out_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.out_btn.setProperty("variant", "ghost")
        self.out_btn.setFixedHeight(24)
        self.out_btn.setToolTip("Set Out point (O)")
        self.out_btn.clicked.connect(self.out_clicked.emit)

        self.clear_range_btn = QPushButton("Clear", self)
        self.clear_range_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_range_btn.setProperty("variant", "ghost")
        self.clear_range_btn.setFixedHeight(24)
        self.clear_range_btn.setToolTip("Clear In/Out range")
        self.clear_range_btn.clicked.connect(self.clear_range_clicked.emit)

        row2.addWidget(self.in_btn)
        row2.addWidget(self.out_btn)
        row2.addWidget(self.clear_range_btn)
        row2.addWidget(Divider(Qt.Orientation.Vertical, self))

        # Directional Flagged flicker & Locked keyframe jump controls
        self.prev_flagged_btn = IconToolButton(
            "flag-prev",
            icon_size=13,
            button_size=24,
            tooltip="Previous Flagged Flicker (Ctrl+Left)",
            parent=self,
        )
        self.prev_flagged_btn.setAccessibleName("Previous flagged flicker frame")
        self.prev_flagged_btn.set_icon_name("flag-prev", color_hex=SEMANTIC_WARNING)
        self.prev_flagged_btn.clicked.connect(self.prev_flagged_clicked.emit)

        self.next_flagged_btn = IconToolButton(
            "flag-next",
            icon_size=13,
            button_size=24,
            tooltip="Next Flagged Flicker (Ctrl+Right)",
            parent=self,
        )
        self.next_flagged_btn.setAccessibleName("Next flagged flicker frame")
        self.next_flagged_btn.set_icon_name("flag-next", color_hex=SEMANTIC_WARNING)
        self.next_flagged_btn.clicked.connect(self.next_flagged_clicked.emit)

        self.prev_key_btn = IconToolButton(
            "key-prev",
            icon_size=13,
            button_size=24,
            tooltip="Previous Locked Key (Shift+Down)",
            parent=self,
        )
        self.prev_key_btn.setAccessibleName("Previous locked keyframe")
        self.prev_key_btn.set_icon_name("key-prev", color_hex=SEMANTIC_LOCKED)
        self.prev_key_btn.clicked.connect(self.prev_key_clicked.emit)

        self.next_key_btn = IconToolButton(
            "key-next",
            icon_size=13,
            button_size=24,
            tooltip="Next Locked Key (Shift+Up)",
            parent=self,
        )
        self.next_key_btn.setAccessibleName("Next locked keyframe")
        self.next_key_btn.set_icon_name("key-next", color_hex=SEMANTIC_LOCKED)
        self.next_key_btn.clicked.connect(self.next_key_clicked.emit)

        row2.addWidget(self.prev_flagged_btn)
        row2.addWidget(self.next_flagged_btn)
        row2.addWidget(self.prev_key_btn)
        row2.addWidget(self.next_key_btn)
        row2.addStretch(1)

        self.active_layer_badge = QLabel("", self)
        self.active_layer_badge.setToolTip("Active layer")
        self.set_active_layer(self._active_layer_name, self._active_layer_color)
        row2.addWidget(self.active_layer_badge)

        self.range_label = QLabel("Range: Full", self)
        self.range_label.setProperty("role", "muted")
        self.range_label.setMinimumWidth(78)
        row2.addWidget(self.range_label)

        row2.addWidget(Divider(Qt.Orientation.Vertical, self))

        # 3-state Audio control: Active / Muted / No Audio Track
        # Uses QToolButton(ToolButtonIconOnly) so .text() stays "Mute"/"Unmute" for tests!
        self.mute_btn = QToolButton(self)
        self.mute_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.mute_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.mute_btn.setProperty("variant", "ghost")
        self.mute_btn.setText("Mute")
        self.mute_btn.setToolTip("Mute audio (Ctrl+M)")
        self.mute_btn.setAccessibleName("Mute audio")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedSize(26, 26)
        self.mute_btn.setIconSize(QSize(16, 16))
        self.mute_btn.setIcon(make_icon("volume-2", 16))
        self.mute_btn.clicked.connect(self._on_mute_clicked)
        row2.addWidget(self.mute_btn)

        self.volume_slider = JumpSlider(Qt.Orientation.Horizontal, self, default_value=100)
        self.volume_slider.setToolTip("Volume (double-click to reset to 100%)")
        self.volume_slider.setAccessibleName("Volume")
        self.volume_slider.setMinimum(0)
        self.volume_slider.setMaximum(100)
        self.volume_slider.setValue(100)
        self.volume_slider.setFixedWidth(72)
        self.volume_slider.valueChanged.connect(self.volume_changed.emit)
        row2.addWidget(self.volume_slider)

        self.readout_label = QLabel("0000 / 0000 · 00:00:00.00", self)
        self.readout_label.setFont(make_mono_font(8))
        self.readout_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.readout_label.setMinimumWidth(168)
        self.readout_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row2.addWidget(self.readout_label)

        outer.addLayout(row2)
        self._set_controls_enabled(False)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.prev_btn,
            self.play_btn,
            self.next_btn,
            self.in_btn,
            self.out_btn,
            self.clear_range_btn,
            self.prev_flagged_btn,
            self.next_flagged_btn,
            self.prev_key_btn,
            self.next_key_btn,
            self.slider,
        ):
            w.setEnabled(enabled)

    def configure(self, frame_count: int, fps: float) -> None:
        self._frame_count = max(0, frame_count)
        self._fps = fps if fps > 0.0 else 24.0
        self._in_frame = None
        self._out_frame = None

        self.slider.blockSignals(True)
        self.slider.setMinimum(0)
        self.slider.setMaximum(max(0, self._frame_count - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)

        self.strip.set_total_frames(self._frame_count)
        self.strip.set_fps(self._fps)
        self.strip.set_current_frame(0)
        self.strip.set_range(None, None)
        self.strip.set_frame_states({})
        self.strip.set_dirty_matte_frames(set())
        self.strip.set_scene_cuts([])
        self._set_controls_enabled(self._frame_count > 0)
        self.set_playing(False)
        self._update_readout(0)
        self._update_range_label()

    def reset(self) -> None:
        self.configure(0, 24.0)
        self.set_has_audio(True)

    def set_current_frame(self, index: int) -> None:
        clamped = 0 if self._frame_count <= 0 else max(0, min(index, self._frame_count - 1))
        self.slider.blockSignals(True)
        self.slider.setValue(clamped)
        self.slider.blockSignals(False)
        if self.slider is not self.strip:
            self.strip.set_current_frame(clamped)
        self._update_readout(clamped)

    def set_playing(self, playing: bool) -> None:
        self.play_btn.set_icon_name("pause" if playing else "play")

    def set_has_audio(self, has_audio: bool) -> None:
        """Distinguish 'Source clip has no audio track' from user-muted audio."""
        self._has_audio = bool(has_audio)
        self.volume_slider.setEnabled(self._has_audio)
        self.mute_btn.setEnabled(self._has_audio)
        self._sync_audio_icon()

    def _sync_audio_icon(self) -> None:
        if not self._has_audio:
            self.mute_btn.setIcon(make_icon("volume-off", 16, TEXT_MUTED))
            self.mute_btn.setToolTip("Source clip has no audio track")
            return
        muted = self.mute_btn.isChecked()
        self.mute_btn.setIcon(
            make_icon(
                "volume-x" if muted else "volume-2", 16, SEMANTIC_WARNING if muted else TEXT_PRIMARY
            )
        )
        self.mute_btn.setToolTip("Unmute audio (Ctrl+M)" if muted else "Mute audio (Ctrl+M)")

    def _on_mute_clicked(self) -> None:
        muted = self.mute_btn.isChecked()
        self.mute_btn.setText("Unmute" if muted else "Mute")
        self._sync_audio_icon()
        self.mute_toggled.emit(muted)

    def set_audio_muted(self, muted: bool) -> None:
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(muted)
        self.mute_btn.blockSignals(False)
        self.mute_btn.setText("Unmute" if muted else "Mute")
        self._sync_audio_icon()

    def is_audio_muted(self) -> bool:
        return self.mute_btn.isChecked()

    def set_audio_volume(self, value: int) -> None:
        clamped = max(0, min(100, value))
        self.volume_slider.blockSignals(True)
        self.volume_slider.setValue(clamped)
        self.volume_slider.blockSignals(False)

    def audio_volume(self) -> int:
        return self.volume_slider.value()

    def set_active_layer(self, name: str, color_rgb: tuple[int, int, int]) -> None:
        """Show the active-layer name badge tinted with its layer color (Stage 3C)."""
        r, g, b = color_rgb
        self._active_layer_name = name
        self._active_layer_color = (int(r), int(g), int(b))
        self.active_layer_badge.setText(f"● {name}")
        self.active_layer_badge.setStyleSheet(
            f"color: #{r:02x}{g:02x}{b:02x}; background-color: {BG_ELEVATED}; "
            f"border: 1px solid #{r:02x}{g:02x}{b:02x}; border-radius: 4px; "
            "padding: 2px 7px; font-size: 11px;"
        )

    def active_layer_name(self) -> str:
        return getattr(self, "_active_layer_name", "Subject 1")

    def set_range(self, in_frame: int | None, out_frame: int | None) -> None:
        self._in_frame = in_frame
        self._out_frame = out_frame
        self.strip.set_range(in_frame, out_frame)
        self._update_range_label()

    def _on_strip_context_menu(self, pos: QPoint) -> None:
        self.mask_context_menu_requested.emit(self.strip.mapToGlobal(pos))

    def _on_strip_frame_clicked(self, idx: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(idx)
        self.slider.blockSignals(False)
        self._update_readout(idx)
        self.frame_selected.emit(idx)

    def _on_slider_changed(self, value: int) -> None:
        self.strip.set_current_frame(value)
        self._update_readout(value)
        self.frame_selected.emit(value)

    def _update_readout(self, frame_idx: int) -> None:
        tc = _format_timecode(frame_idx, self._fps)
        self.readout_label.setText(f"{frame_idx:04d} / {self._frame_count:04d} · {tc}")

    def _update_range_label(self) -> None:
        if self._in_frame is None and self._out_frame is None:
            self.range_label.setText("Range: Full")
        else:
            in_s = "-" if self._in_frame is None else str(self._in_frame)
            out_s = "-" if self._out_frame is None else str(self._out_frame)
            self.range_label.setText(f"Range: {in_s}–{out_s}")
