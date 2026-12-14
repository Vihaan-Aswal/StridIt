"""Timeline scrubber, In/Out range markers, and mask-state strip (M1-09, FR-M06)."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class MaskStateStrip(QWidget):
    """Color strip above slider: grey=none, blue=AI, orange=locked, red=lost, yellow=cut/flag."""

    frame_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(10)
        self._total_frames: int = 0
        self._in_frame: int | None = None
        self._out_frame: int | None = None
        self._states: dict[int, str] = {}
        self._scene_cuts: list[int] = []
        self._flagged_frames: list[int] = []

    def set_total_frames(self, total: int) -> None:
        self._total_frames = max(0, total)
        self.update()

    def set_range(self, in_frame: int | None, out_frame: int | None) -> None:
        self._in_frame = in_frame
        self._out_frame = out_frame
        self.update()

    def set_frame_states(self, states: dict[int, str]) -> None:
        self._states = dict(states)
        self.update()

    def set_scene_cuts(self, cuts: list[int]) -> None:
        self._scene_cuts = list(cuts)
        self.update()

    def set_flagged_frames(self, frames: list[int]) -> None:
        """Mark frames with >20% mask-area jumps as amber warning ticks (T-Q02, v0.2-C)."""
        self._flagged_frames = sorted(set(frames))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._total_frames > 0:
            w = max(1.0, float(self.width()))
            idx = int((event.position().x() / w) * self._total_frames)
            idx = max(0, min(self._total_frames - 1, idx))
            self.frame_clicked.emit(idx)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            w = float(self.width())
            h = float(self.height())
            painter.fillRect(QRectF(0.0, 0.0, w, h), QColor(70, 72, 78))

            if self._total_frames <= 0:
                return

            if self._in_frame is not None or self._out_frame is not None:
                lo = 0 if self._in_frame is None else max(0, self._in_frame)
                hi = (
                    self._total_frames - 1
                    if self._out_frame is None
                    else min(self._total_frames - 1, self._out_frame)
                )
                if lo > hi:
                    lo, hi = hi, lo
                x0 = (lo / self._total_frames) * w
                x1 = ((hi + 1) / self._total_frames) * w
                painter.fillRect(
                    QRectF(x0, 0.0, max(2.0, x1 - x0), h),
                    QColor(100, 125, 165),
                )

            frame_w = max(1.0, w / self._total_frames)
            for idx, state in self._states.items():
                if idx < 0 or idx >= self._total_frames:
                    continue
                color = (
                    QColor(52, 199, 120)
                    if state == "refined"
                    else QColor(235, 145, 52)
                    if state == "locked"
                    else QColor(64, 132, 224)
                    if state == "ai"
                    else QColor(215, 65, 65)
                    if state == "lost"
                    else QColor(70, 72, 78)
                )
                x = (idx / self._total_frames) * w
                painter.fillRect(QRectF(x, 0.0, frame_w, h), color)

            for cut_idx in self._scene_cuts:
                if 0 <= cut_idx < self._total_frames:
                    cx = (cut_idx / self._total_frames) * w
                    painter.fillRect(QRectF(cx, 0.0, 2.0, h), QColor(245, 210, 60))

            for flag_idx in self._flagged_frames:
                if 0 <= flag_idx < self._total_frames:
                    fx = (flag_idx / self._total_frames) * w
                    painter.fillRect(
                        QRectF(fx, 0.0, max(2.0, frame_w), h * 0.55), QColor(255, 196, 0)
                    )
        finally:
            painter.end()


def _format_timecode(frame_idx: int, fps: float) -> str:
    safe_fps = fps if fps > 0.0 else 24.0
    total_sec = max(0.0, frame_idx / safe_fps)
    hours = int(total_sec // 3600)
    minutes = int((total_sec % 3600) // 60)
    seconds = total_sec % 60.0
    return f"{hours:02d}:{minutes:02d}:{seconds:05.2f}"


class TimelineWidget(QFrame):
    """Bottom timeline bar with transport, In/Out range controls, slider, and readout."""

    frame_selected = Signal(int)
    play_toggled = Signal()
    step_requested = Signal(int)
    in_clicked = Signal()
    out_clicked = Signal()
    clear_range_clicked = Signal()
    mask_context_menu_requested = Signal(object)
    mute_toggled = Signal(bool)
    volume_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self._frame_count: int = 0
        self._fps: float = 24.0
        self._in_frame: int | None = None
        self._out_frame: int | None = None
        self._active_layer_name: str = "Subject 1"
        self._active_layer_color: tuple[int, int, int] = (235, 55, 55)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(6)

        self.prev_btn = QPushButton("◀")
        self.prev_btn.setToolTip("Previous frame (Left)")
        self.prev_btn.setFixedWidth(32)
        self.prev_btn.clicked.connect(lambda: self.step_requested.emit(-1))

        self.play_btn = QPushButton("▶")
        self.play_btn.setToolTip("Play / Pause (Space)")
        self.play_btn.setFixedWidth(36)
        self.play_btn.clicked.connect(self.play_toggled.emit)

        self.next_btn = QPushButton("▶▶")
        self.next_btn.setToolTip("Next frame (Right)")
        self.next_btn.setFixedWidth(36)
        self.next_btn.clicked.connect(lambda: self.step_requested.emit(1))

        self.in_btn = QPushButton("In")
        self.in_btn.setToolTip("Set In point (I)")
        self.in_btn.clicked.connect(self.in_clicked.emit)

        self.out_btn = QPushButton("Out")
        self.out_btn.setToolTip("Set Out point (O)")
        self.out_btn.clicked.connect(self.out_clicked.emit)

        self.clear_range_btn = QPushButton("Clear")
        self.clear_range_btn.setToolTip("Clear In/Out range")
        self.clear_range_btn.clicked.connect(self.clear_range_clicked.emit)

        self.mute_btn = QPushButton("Mute")
        self.mute_btn.setToolTip("Mute audio (Ctrl+M)")
        self.mute_btn.setAccessibleName("Mute audio")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedWidth(68)
        self.mute_btn.clicked.connect(self._on_mute_clicked)

        self.volume_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.volume_slider.setToolTip("Volume")
        self.volume_slider.setAccessibleName("Volume")
        self.volume_slider.setMinimum(0)
        self.volume_slider.setMaximum(100)
        self.volume_slider.setValue(100)
        self.volume_slider.setFixedWidth(90)
        self.volume_slider.valueChanged.connect(self.volume_changed.emit)

        center_col = QWidget(self)
        center_layout = QVBoxLayout(center_col)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.setSpacing(2)

        self.strip = MaskStateStrip(center_col)
        self.strip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.strip.customContextMenuRequested.connect(self._on_strip_context_menu)
        self.slider = QSlider(Qt.Orientation.Horizontal, center_col)
        # Keep the scrub slider usable when transport controls widen the bar (T-U07).
        self.slider.setMinimumWidth(100)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.valueChanged.connect(self._on_slider_changed)

        center_layout.addWidget(self.strip)
        center_layout.addWidget(self.slider)

        self.active_layer_badge = QLabel("● Subject 1", self)
        self.active_layer_badge.setToolTip("Active layer")
        self.active_layer_badge.setStyleSheet(
            "color: #ffb4b4; background-color: #3a2a2e; border: 1px solid #6b4a52; "
            "border-radius: 3px; padding: 1px 6px;"
        )

        self.range_label = QLabel("Range: Full")
        self.range_label.setMinimumWidth(96)

        self.readout_label = QLabel("frame 0000 / 0000 | 00:00:00.00")
        self.readout_label.setMinimumWidth(210)

        layout.addWidget(self.prev_btn)
        layout.addWidget(self.play_btn)
        layout.addWidget(self.next_btn)
        layout.addWidget(self.in_btn)
        layout.addWidget(self.out_btn)
        layout.addWidget(self.clear_range_btn)
        layout.addWidget(self.mute_btn)
        layout.addWidget(self.volume_slider)
        layout.addWidget(center_col, stretch=1)
        layout.addWidget(self.active_layer_badge)
        layout.addWidget(self.range_label)
        layout.addWidget(self.readout_label)

        self._set_controls_enabled(False)

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.prev_btn,
            self.play_btn,
            self.next_btn,
            self.in_btn,
            self.out_btn,
            self.clear_range_btn,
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
        self.strip.set_range(None, None)
        self.strip.set_frame_states({})
        self.strip.set_scene_cuts([])
        self._set_controls_enabled(self._frame_count > 0)
        self.set_playing(False)
        self._update_readout(0)
        self._update_range_label()

    def reset(self) -> None:
        self.configure(0, 24.0)

    def set_current_frame(self, index: int) -> None:
        clamped = 0 if self._frame_count <= 0 else max(0, min(index, self._frame_count - 1))
        self.slider.blockSignals(True)
        self.slider.setValue(clamped)
        self.slider.blockSignals(False)
        self._update_readout(clamped)

    def set_playing(self, playing: bool) -> None:
        self.play_btn.setText("⏸" if playing else "▶")

    def _on_mute_clicked(self) -> None:
        muted = self.mute_btn.isChecked()
        self.mute_btn.setText("Unmute" if muted else "Mute")
        self.mute_toggled.emit(muted)

    def set_audio_muted(self, muted: bool) -> None:
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(muted)
        self.mute_btn.blockSignals(False)
        self.mute_btn.setText("Unmute" if muted else "Mute")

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
            f"color: #{r:02x}{g:02x}{b:02x}; background-color: #26262e; "
            f"border: 1px solid #{r:02x}{g:02x}{b:02x}; border-radius: 3px; padding: 1px 6px;"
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

    def _on_slider_changed(self, value: int) -> None:
        self._update_readout(value)
        self.frame_selected.emit(value)

    def _update_readout(self, frame_idx: int) -> None:
        tc = _format_timecode(frame_idx, self._fps)
        self.readout_label.setText(f"frame {frame_idx:04d} / {self._frame_count:04d} | {tc}")

    def _update_range_label(self) -> None:
        if self._in_frame is None and self._out_frame is None:
            self.range_label.setText("Range: Full")
        else:
            in_s = "-" if self._in_frame is None else str(self._in_frame)
            out_s = "-" if self._out_frame is None else str(self._out_frame)
            self.range_label.setText(f"Range: {in_s}–{out_s}")
