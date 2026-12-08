"""Left-hand prompting and tracking tools panel with hardware gate banner (M3-09, M3-11)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from vmt.app.viewer import ToolMode


class ToolsPanel(QFrame):
    """Prompt tool selector, tracking triggers, and AI hardware-gate warning."""

    tool_selected = Signal(str)
    undo_prompt_clicked = Signal()
    clear_prompts_clicked = Signal()
    track_forward_clicked = Signal()
    track_range_clicked = Signal()
    track_full_clicked = Signal()
    cancel_track_clicked = Signal()
    refine_matte_clicked = Signal()
    cancel_matte_clicked = Signal()
    matting_quality_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumWidth(160)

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

        self.point_pos_btn = QPushButton("Point (+)", content)
        self.point_neg_btn = QPushButton("Point (−)", content)
        self.box_btn = QPushButton("Box", content)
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
            (self.point_pos_btn, "point_pos"),
            (self.point_neg_btn, "point_neg"),
            (self.box_btn, "box"),
            (self.pan_btn, "pan"),
        ):
            btn.setCheckable(True)
            btn.setStyleSheet(tool_btn_style)
            self._tool_group.addButton(btn)
            btn.clicked.connect(lambda _chk=False, m=mode: self.tool_selected.emit(m))
            layout.addWidget(btn)
        self.point_pos_btn.setChecked(True)

        self.click_hint_label = QLabel(
            "Point (+): L=Add, R=Remove · Point (−): L=Remove, R=Add",
            content,
        )
        self.click_hint_label.setWordWrap(True)
        self.click_hint_label.setStyleSheet("color: #a0a0b0; font-size: 11px;")
        layout.addWidget(self.click_hint_label)

        self.undo_prompt_btn = QPushButton("Undo Prompt", content)
        self.undo_prompt_btn.clicked.connect(self.undo_prompt_clicked.emit)
        layout.addWidget(self.undo_prompt_btn)

        self.clear_prompts_btn = QPushButton("Clear Prompts", content)
        self.clear_prompts_btn.clicked.connect(self.clear_prompts_clicked.emit)
        layout.addWidget(self.clear_prompts_btn)

        sep = QFrame(content)
        sep.setFrameShape(QFrame.Shape.HLine)
        layout.addWidget(sep)

        self.track_forward_btn = QPushButton("Track Forward (T)", content)
        self.track_forward_btn.clicked.connect(self.track_forward_clicked.emit)
        layout.addWidget(self.track_forward_btn)

        self.track_range_btn = QPushButton("Track Range", content)
        self.track_range_btn.clicked.connect(self.track_range_clicked.emit)
        layout.addWidget(self.track_range_btn)

        self.track_full_btn = QPushButton("Track Full", content)
        self.track_full_btn.clicked.connect(self.track_full_clicked.emit)
        layout.addWidget(self.track_full_btn)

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
        self.matte_quality_combo.currentIndexChanged.connect(
            lambda: self.matting_quality_changed.emit(self.selected_matting_budget_mp())
        )
        layout.addWidget(self.matte_quality_combo)

        self.refine_matte_btn = QPushButton("Refine Matte (Final)", content)
        self.refine_matte_btn.clicked.connect(self.refine_matte_clicked.emit)
        layout.addWidget(self.refine_matte_btn)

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

    def selected_matting_budget_mp(self) -> float:
        return float(self.matte_quality_combo.currentData())

    def set_matting_budget_mp(self, budget_mp: float) -> None:
        idx = 1 if budget_mp >= 0.8 else 0
        self.matte_quality_combo.setCurrentIndex(idx)

    def set_tool_mode(self, mode: ToolMode) -> None:
        mapping = {
            "point_pos": self.point_pos_btn,
            "point_neg": self.point_neg_btn,
            "box": self.box_btn,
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
        for w in (
            self.point_pos_btn,
            self.point_neg_btn,
            self.box_btn,
            self.undo_prompt_btn,
            self.clear_prompts_btn,
            self.track_forward_btn,
            self.track_range_btn,
            self.track_full_btn,
            self.matte_quality_combo,
            self.refine_matte_btn,
        ):
            w.setEnabled(can_ai)
        self.pan_btn.setEnabled(self._clip_loaded)
