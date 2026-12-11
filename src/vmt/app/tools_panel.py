"""Left-hand prompting, brush/eraser, and tracking tools panel (M3-09, M3-11, M4-03)."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from vmt.app.viewer import ToolMode


class ToolsPanel(QFrame):
    """Prompt/brush tool selector, tracking/matting triggers, and hardware-gate warning."""

    tool_selected = Signal(str)
    brush_size_changed = Signal(int)
    brush_hardness_changed = Signal(int)
    undo_prompt_clicked = Signal()
    clear_prompts_clicked = Signal()
    track_backward_clicked = Signal()
    track_clicked = Signal()
    track_forward_clicked = Signal()
    cancel_track_clicked = Signal()
    refine_matte_clicked = Signal()
    preview_matte_clicked = Signal()
    cancel_matte_clicked = Signal()
    matting_quality_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumWidth(170)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        heading = QLabel("TOOLS", self)
        heading.setStyleSheet("font-weight: bold;")
        outer.addWidget(heading)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)

        self.point_btn = QPushButton("Point (+/−)", content)
        self.box_btn = QPushButton("Box", content)
        self.brush_btn = QPushButton("Brush (B)", content)
        self.eraser_btn = QPushButton("Eraser (E)", content)
        self.pan_btn = QPushButton("Pan", content)

        tool_btn_style = (
            "QPushButton { padding: 5px 8px; border: 1px solid #4a4a55; "
            "border-radius: 4px; background-color: #2d2d34; color: #e2e2e8; }\n"
            "QPushButton:hover:enabled { background-color: #3a3a44; border-color: #6b6b7a; }\n"
            "QPushButton:checked { background-color: #2563eb; color: #ffffff; "
            "border: 2px solid #93c5fd; font-weight: bold; }\n"
            "QPushButton:disabled { color: #70707c; background-color: #222228; "
            "border-color: #33333c; }"
        )

        for btn, mode in (
            (self.point_btn, "point"),
            (self.box_btn, "box"),
            (self.brush_btn, "brush"),
            (self.eraser_btn, "eraser"),
            (self.pan_btn, "pan"),
        ):
            btn.setCheckable(True)
            btn.setStyleSheet(tool_btn_style)
            self._tool_group.addButton(btn)
            btn.clicked.connect(lambda _chk=False, m=mode: self.tool_selected.emit(m))
            layout.addWidget(btn)
        self.point_btn.setChecked(True)

        self.click_hint_label = QLabel(
            "Point (+/−): L-click/drag = Add · R-click/drag = Remove",
            content,
        )
        self.click_hint_label.setWordWrap(True)
        self.click_hint_label.setStyleSheet("color: #a0a0b0; font-size: 11px;")
        layout.addWidget(self.click_hint_label)

        size_row = QHBoxLayout()
        size_row.setContentsMargins(0, 0, 0, 0)
        self.brush_size_label = QLabel("Size: 24 px", content)
        self.brush_size_label.setStyleSheet("font-size: 11px; color: #c8c8d4;")
        size_row.addWidget(self.brush_size_label)
        layout.addLayout(size_row)

        self.brush_size_slider = QSlider(Qt.Orientation.Horizontal, content)
        self.brush_size_slider.setRange(4, 120)
        self.brush_size_slider.setValue(24)
        self.brush_size_slider.valueChanged.connect(self._on_size_slider)
        layout.addWidget(self.brush_size_slider)

        hard_row = QHBoxLayout()
        hard_row.setContentsMargins(0, 0, 0, 0)
        self.brush_hardness_label = QLabel("Hardness: 80%", content)
        self.brush_hardness_label.setStyleSheet("font-size: 11px; color: #c8c8d4;")
        hard_row.addWidget(self.brush_hardness_label)
        layout.addLayout(hard_row)

        self.brush_hardness_slider = QSlider(Qt.Orientation.Horizontal, content)
        self.brush_hardness_slider.setRange(0, 100)
        self.brush_hardness_slider.setValue(80)
        self.brush_hardness_slider.valueChanged.connect(self._on_hardness_slider)
        layout.addWidget(self.brush_hardness_slider)

        self.undo_prompt_btn = QPushButton("Undo Prompt", content)
        self.undo_prompt_btn.clicked.connect(self.undo_prompt_clicked.emit)
        layout.addWidget(self.undo_prompt_btn)

        self.clear_prompts_btn = QPushButton("Clear Prompts", content)
        self.clear_prompts_btn.clicked.connect(self.clear_prompts_clicked.emit)
        layout.addWidget(self.clear_prompts_btn)

        sep = QFrame(content)
        sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)

        track_row = QHBoxLayout()
        track_row.setContentsMargins(0, 0, 0, 0)
        track_row.setSpacing(4)

        self.track_backward_btn = QPushButton("◀", content)
        self.track_backward_btn.setFixedWidth(36)
        self.track_backward_btn.setToolTip(
            "Track Backward from current frame (Shift+T) — stops at locked keys / scene cuts"
        )
        self.track_backward_btn.clicked.connect(self.track_backward_clicked.emit)
        track_row.addWidget(self.track_backward_btn)

        self.track_btn = QPushButton("Track (T)", content)
        self.track_btn.setToolTip(
            "Smart bidirectional track from current frame across active I/O range "
            "(or full clip), stopping at locked keys / scene cuts"
        )
        self.track_btn.clicked.connect(self.track_clicked.emit)
        track_row.addWidget(self.track_btn, stretch=1)

        self.track_forward_btn = QPushButton("▶", content)
        self.track_forward_btn.setFixedWidth(36)
        self.track_forward_btn.setToolTip(
            "Track Forward from current frame — stops at locked keys / scene cuts"
        )
        self.track_forward_btn.clicked.connect(self.track_forward_clicked.emit)
        track_row.addWidget(self.track_forward_btn)

        layout.addLayout(track_row)

        self.cancel_track_btn = QPushButton("Cancel Track", content)
        self.cancel_track_btn.setVisible(False)
        self.cancel_track_btn.clicked.connect(self.cancel_track_clicked.emit)
        layout.addWidget(self.cancel_track_btn)

        sep2 = QFrame(content)
        sep2.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep2)

        matte_lbl = QLabel("Final Quality Matting", content)
        matte_lbl.setStyleSheet("color: #c8c8d4; font-size: 11px; font-weight: bold;")
        layout.addWidget(matte_lbl)

        self.matte_quality_combo = QComboBox(content)
        self.matte_quality_combo.addItem("Standard (0.42 MP)", 0.42)
        self.matte_quality_combo.addItem("High Detail (0.94 MP)", 0.94)
        self.matte_quality_combo.addItem("Ultra / Native (2.07 MP)", 2.07)
        self.matte_quality_combo.currentIndexChanged.connect(
            lambda: self.matting_quality_changed.emit(self.selected_matting_budget_mp())
        )
        layout.addWidget(self.matte_quality_combo)

        self.refine_matte_btn = QPushButton("Refine Matte (Final)", content)
        self.refine_matte_btn.clicked.connect(self.refine_matte_clicked.emit)
        layout.addWidget(self.refine_matte_btn)

        self.preview_matte_btn = QPushButton("Preview Matte (24f)", content)
        self.preview_matte_btn.setToolTip(
            "Preview Final Quality matting on 24 frames starting from current frame (FR-F05)"
        )
        self.preview_matte_btn.clicked.connect(self.preview_matte_clicked.emit)
        layout.addWidget(self.preview_matte_btn)

        self.cancel_matte_btn = QPushButton("Cancel Matte", content)
        self.cancel_matte_btn.setVisible(False)
        self.cancel_matte_btn.clicked.connect(self.cancel_matte_clicked.emit)
        layout.addWidget(self.cancel_matte_btn)

        self.ai_warning_label = QLabel("", content)
        self.ai_warning_label.setWordWrap(True)
        self.ai_warning_label.setVisible(False)
        self.ai_warning_label.setStyleSheet(
            "background-color: #4a1e1e; color: #ffb4b4; "
            "border: 1px solid #a83838; border-radius: 4px; padding: 6px;"
        )
        layout.addWidget(self.ai_warning_label)
        layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)

        self._ai_enabled = True
        self._clip_loaded = False
        self._tracking_active = False
        self._matting_active = False
        self._refresh_enabled()

    def _on_size_slider(self, value: int) -> None:
        self.brush_size_label.setText(f"Size: {value} px")
        self.brush_size_changed.emit(value)

    def _on_hardness_slider(self, value: int) -> None:
        self.brush_hardness_label.setText(f"Hardness: {value}%")
        self.brush_hardness_changed.emit(value)

    def brush_size(self) -> int:
        return int(self.brush_size_slider.value())

    def set_brush_size(self, size: int) -> None:
        clamped = max(4, min(120, int(size)))
        self.brush_size_slider.setValue(clamped)

    def brush_hardness(self) -> int:
        return int(self.brush_hardness_slider.value())

    def set_brush_hardness(self, hardness_pct: int) -> None:
        clamped = max(0, min(100, int(hardness_pct)))
        self.brush_hardness_slider.setValue(clamped)

    def selected_matting_budget_mp(self) -> float:
        return float(self.matte_quality_combo.currentData())

    def set_matting_budget_mp(self, budget_mp: float) -> None:
        if budget_mp > 1.0 and self.matte_quality_combo.count() >= 3:
            idx = 2
        elif budget_mp >= 0.8:
            idx = 1
        else:
            idx = 0
        self.matte_quality_combo.setCurrentIndex(idx)

    def set_matting_engine(self, engine: str) -> None:
        """Cap Ultra (2.07 MP) when fallback MatAnyone 2 engine is selected (CR-09)."""
        allow_ultra = engine == "matanyone_e"
        if not allow_ultra and self.matte_quality_combo.currentIndex() == 2:
            self.matte_quality_combo.setCurrentIndex(1)
        model = self.matte_quality_combo.model()
        item_fn = getattr(model, "item", None)
        if callable(item_fn):
            item = item_fn(2)
            if item is not None:
                item.setEnabled(allow_ultra)

    def set_tool_mode(self, mode: ToolMode) -> None:
        mapping = {
            "point": self.point_btn,
            "box": self.box_btn,
            "brush": self.brush_btn,
            "eraser": self.eraser_btn,
            "pan": self.pan_btn,
        }
        btn = mapping.get(mode)
        if btn is not None:
            btn.setChecked(True)

    def set_ai_enabled(self, enabled: bool, reason: str | None = None) -> None:
        self._ai_enabled = enabled
        if not enabled and reason:
            self.ai_warning_label.setText(f"⚠ {reason}")
            self.ai_warning_label.setVisible(True)
        else:
            self.ai_warning_label.setText("")
            self.ai_warning_label.setVisible(False)
        self._refresh_enabled()

    def set_clip_loaded(self, loaded: bool) -> None:
        self._clip_loaded = loaded
        self._refresh_enabled()

    def set_tracking_active(self, active: bool) -> None:
        self._tracking_active = active
        self.cancel_track_btn.setText("Cancel Track")
        self.cancel_track_btn.setEnabled(True)
        self.cancel_track_btn.setVisible(active)
        self._refresh_enabled()

    def set_tracking_cancelling(self) -> None:
        self.cancel_track_btn.setText("Cancelling...")
        self.cancel_track_btn.setEnabled(False)
        self.cancel_track_btn.setVisible(True)

    def set_matting_active(self, active: bool) -> None:
        self._matting_active = active
        self.cancel_matte_btn.setText("Cancel Matte")
        self.cancel_matte_btn.setEnabled(True)
        self.cancel_matte_btn.setVisible(active)
        self._refresh_enabled()

    def set_matting_cancelling(self) -> None:
        self.cancel_matte_btn.setText("Cancelling...")
        self.cancel_matte_btn.setEnabled(False)
        self.cancel_matte_btn.setVisible(True)

    def _refresh_enabled(self) -> None:
        busy = self._tracking_active or self._matting_active
        can_ai = self._ai_enabled and self._clip_loaded and not busy
        can_edit = self._clip_loaded and not busy
        for w in (
            self.point_btn,
            self.box_btn,
            self.undo_prompt_btn,
            self.clear_prompts_btn,
            self.track_backward_btn,
            self.track_btn,
            self.track_forward_btn,
            self.matte_quality_combo,
            self.refine_matte_btn,
            self.preview_matte_btn,
        ):
            w.setEnabled(can_ai)
        for w_edit in (
            self.brush_btn,
            self.eraser_btn,
            self.brush_size_slider,
            self.brush_hardness_slider,
        ):
            w_edit.setEnabled(can_edit)
        self.pan_btn.setEnabled(self._clip_loaded)
