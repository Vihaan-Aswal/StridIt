"""Left 48 px SVG tool rail, 34 px Top Canvas Bar, and pinned Pipeline Card (M3-09, FR-Y09)."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.icons import make_icon
from vmt.app.ui.primitives import (
    Divider,
    IconToolButton,
    JumpSlider,
    install_wheel_guard,
    make_mono_font,
)
from vmt.app.ui.tokens import (
    BG_ELEVATED,
    BG_SURFACE,
    BORDER_SUBTLE,
    SEMANTIC_WARNING,
    TEXT_SECONDARY,
)
from vmt.app.viewer import ToolMode

_QC_MODES: tuple[tuple[str, str], ...] = (
    ("fill", "Overlay"),
    ("outline", "Outline"),
    ("matte", "Alpha"),
    ("checkerboard", "Checker"),
    ("green", "Green"),
    ("magenta", "Magenta"),
    ("source", "Orig"),
)


class TopCanvasBar(QFrame):
    """34 px contextual bar above the workspace splitter: tool options (left) + QC/Zoom (right)."""

    display_mode_selected = Signal(str)
    zoom_fit_clicked = Signal()
    zoom_100_clicked = Signal()
    zoom_in_clicked = Signal()
    zoom_out_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "bar")
        self.setFixedHeight(34)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(6)

        # Left: Contextual active-tool options & hint
        self.click_hint_label = QLabel(
            "Point (+/−): L-click/drag = Add · R-click/drag = Remove",
            self,
        )
        self.click_hint_label.setProperty("role", "muted")
        layout.addWidget(self.click_hint_label)

        self.undo_prompt_btn = QPushButton("Undo Prompt", self)
        self.undo_prompt_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_prompt_btn.setProperty("variant", "subtle")
        self.undo_prompt_btn.setFixedHeight(24)
        layout.addWidget(self.undo_prompt_btn)

        self.clear_prompts_btn = QPushButton("Clear Prompts", self)
        self.clear_prompts_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_prompts_btn.setProperty("variant", "subtle")
        self.clear_prompts_btn.setFixedHeight(24)
        layout.addWidget(self.clear_prompts_btn)

        self._brush_container = QWidget(self)
        brush_row = QHBoxLayout(self._brush_container)
        brush_row.setContentsMargins(0, 0, 0, 0)
        brush_row.setSpacing(6)

        self.brush_size_label = QLabel("Size: 24 px", self._brush_container)
        self.brush_size_label.setFont(make_mono_font(8))
        self.brush_size_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        brush_row.addWidget(self.brush_size_label)

        self.brush_size_slider = JumpSlider(
            Qt.Orientation.Horizontal, self._brush_container, default_value=24
        )
        self.brush_size_slider.setRange(4, 120)
        self.brush_size_slider.setValue(24)
        self.brush_size_slider.setFixedWidth(96)
        brush_row.addWidget(self.brush_size_slider)

        self.brush_hardness_label = QLabel("Hardness: 80%", self._brush_container)
        self.brush_hardness_label.setFont(make_mono_font(8))
        self.brush_hardness_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        brush_row.addWidget(self.brush_hardness_label)

        self.brush_hardness_slider = JumpSlider(
            Qt.Orientation.Horizontal, self._brush_container, default_value=80
        )
        self.brush_hardness_slider.setRange(0, 100)
        self.brush_hardness_slider.setValue(80)
        self.brush_hardness_slider.setFixedWidth(84)
        brush_row.addWidget(self.brush_hardness_slider)

        self._brush_container.setVisible(False)
        layout.addWidget(self._brush_container)

        self.locked_banner = QLabel("", self)
        self.locked_banner.setProperty("callout", "warning")
        self.locked_banner.setVisible(False)
        layout.addWidget(self.locked_banner)

        layout.addStretch(1)

        # Right: 7-mode Matte QC Backdrop Switcher (unobstructed above canvas)
        self._qc_group = QButtonGroup(self)
        self._qc_group.setExclusive(True)
        self.qc_buttons: dict[str, QPushButton] = {}
        for mode_key, label in _QC_MODES:
            btn = QPushButton(label, self)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCheckable(True)
            btn.setFixedHeight(24)
            btn.setStyleSheet("QPushButton { padding: 2px 7px; font-size: 11px; }")
            btn.setToolTip(f"Display mode: {label} (M to cycle, hold \\ for Original)")
            btn.clicked.connect(lambda _c=False, m=mode_key: self.display_mode_selected.emit(m))
            self._qc_group.addButton(btn)
            self.qc_buttons[mode_key] = btn
            layout.addWidget(btn)
        self.qc_buttons["fill"].setChecked(True)

        layout.addWidget(Divider(Qt.Orientation.Vertical, self))

        # Zoom Pill: - | 100% | + | Fit
        self.zoom_out_btn = IconToolButton(
            "zoom-out", icon_size=13, button_size=24, tooltip="Zoom Out (Ctrl+-)", parent=self
        )
        self.zoom_out_btn.clicked.connect(self.zoom_out_clicked.emit)
        layout.addWidget(self.zoom_out_btn)

        self.zoom_100_btn = QPushButton("1:1", self)
        self.zoom_100_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_100_btn.setFont(make_mono_font(8))
        self.zoom_100_btn.setFixedSize(34, 24)
        self.zoom_100_btn.setToolTip("Zoom 100% (1)")
        self.zoom_100_btn.clicked.connect(self.zoom_100_clicked.emit)
        layout.addWidget(self.zoom_100_btn)

        self.zoom_readout_label = QLabel("Fit", self)
        self.zoom_readout_label.setFont(make_mono_font(8))
        self.zoom_readout_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_readout_label.setFixedSize(56, 24)
        self.zoom_readout_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        layout.addWidget(self.zoom_readout_label)

        self.zoom_in_btn = IconToolButton(
            "zoom-in", icon_size=13, button_size=24, tooltip="Zoom In (Ctrl+=)", parent=self
        )
        self.zoom_in_btn.clicked.connect(self.zoom_in_clicked.emit)
        layout.addWidget(self.zoom_in_btn)

        self.zoom_fit_btn = IconToolButton(
            "maximize", icon_size=13, button_size=24, tooltip="Zoom Fit (F / Ctrl+0)", parent=self
        )
        self.zoom_fit_btn.clicked.connect(self.zoom_fit_clicked.emit)
        layout.addWidget(self.zoom_fit_btn)

    def set_tool_context(self, mode: ToolMode) -> None:
        is_brush = mode in ("brush", "eraser")
        is_prompt = mode in ("point", "box")
        self._brush_container.setVisible(is_brush)
        self.undo_prompt_btn.setVisible(is_prompt)
        self.clear_prompts_btn.setVisible(is_prompt)
        hints: dict[str, str] = {
            "point": "Point (+/−): L-click/drag = Add · R-click/drag = Remove",
            "box": "Box (R): Drag rectangle around subject",
            "brush": "Brush (B): [ / ] size · Shift+[ / ] hardness",
            "eraser": "Eraser (E): [ / ] size · Shift+[ / ] hardness",
            "pan": "Pan (H): Drag canvas · Middle-drag or Alt+drag anytime",
        }
        self.click_hint_label.setText(hints.get(mode, hints["point"]))

    def set_display_mode(self, mode: str) -> None:
        btn = self.qc_buttons.get(mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def set_zoom_display(self, zoom: float, is_fit: bool) -> None:
        pct = round(zoom * 100)
        text = f"Fit {pct}%" if is_fit else f"{pct}%"
        if self.zoom_readout_label.text() != text:
            self.zoom_readout_label.setText(text)

    def set_locked_layer_notice(self, layer_name: str | None) -> None:
        if layer_name:
            self.locked_banner.setText(f"Layer '{layer_name}' is locked")
            self.locked_banner.setVisible(True)
        else:
            self.locked_banner.setVisible(False)


class PipelineCard(QFrame):
    """Pinned top card in the Right Studio Dock (~115 px, never scrolls away)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("role", "card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        heading = QLabel("PIPELINE", self)
        heading.setProperty("role", "section-title")
        layout.addWidget(heading)

        # Row 1: Segmented Track Pill (◀ | Track (T) | ▶)
        track_row = QHBoxLayout()
        track_row.setContentsMargins(0, 0, 0, 0)
        track_row.setSpacing(4)

        self.track_backward_btn = QToolButton(self)
        self.track_backward_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_backward_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.track_backward_btn.setText("◀")
        self.track_backward_btn.setIcon(make_icon("track-back", 14))
        self.track_backward_btn.setIconSize(QSize(14, 14))
        self.track_backward_btn.setFixedSize(28, 28)
        self.track_backward_btn.setToolTip(
            "Track Backward from current frame (Shift+T) — stops at locked keys / scene cuts"
        )
        track_row.addWidget(self.track_backward_btn)

        self.track_btn = QPushButton("Track (T)", self)
        self.track_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_btn.setProperty("variant", "primary")
        self.track_btn.setFixedHeight(28)
        self.track_btn.setToolTip(
            "Smart bidirectional track from current frame across active I/O range "
            "(or full clip), stopping at locked keys / scene cuts"
        )
        track_row.addWidget(self.track_btn, stretch=1)

        self.track_forward_btn = QToolButton(self)
        self.track_forward_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_forward_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.track_forward_btn.setText("▶")
        self.track_forward_btn.setIcon(make_icon("track-forward", 14))
        self.track_forward_btn.setIconSize(QSize(14, 14))
        self.track_forward_btn.setFixedSize(28, 28)
        self.track_forward_btn.setToolTip(
            "Track Forward from current frame (Alt+T) — stops at locked keys / scene cuts"
        )
        track_row.addWidget(self.track_forward_btn)
        layout.addLayout(track_row)

        self.cancel_track_btn = QPushButton("Cancel Track", self)
        self.cancel_track_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cancel_track_btn.setProperty("variant", "danger")
        self.cancel_track_btn.setVisible(False)
        layout.addWidget(self.cancel_track_btn)

        # Row 2: Quality selector + Refine Matte primary CTA
        matte_row = QHBoxLayout()
        matte_row.setContentsMargins(0, 0, 0, 0)
        matte_row.setSpacing(4)

        self.matte_quality_combo = QComboBox(self)
        self.matte_quality_combo.addItem("Standard (0.42 MP)", 0.42)
        self.matte_quality_combo.addItem("High (0.94 MP)", 0.94)
        self.matte_quality_combo.addItem("Ultra (2.07 MP)", 2.07)
        install_wheel_guard(self.matte_quality_combo)
        matte_row.addWidget(self.matte_quality_combo, stretch=1)

        self.refine_matte_btn = QPushButton("Refine Matte", self)
        self.refine_matte_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refine_matte_btn.setFixedHeight(26)
        self.refine_matte_btn.setToolTip("Refine Final Quality matte for active layer (Ctrl+R)")
        matte_row.addWidget(self.refine_matte_btn, stretch=1)
        layout.addLayout(matte_row)

        # Row 3: Compact secondary matting actions
        sec_row = QHBoxLayout()
        sec_row.setContentsMargins(0, 0, 0, 0)
        sec_row.setSpacing(4)

        self.refine_all_layers_btn = QPushButton("Refine All", self)
        self.refine_all_layers_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refine_all_layers_btn.setFixedHeight(24)
        self.refine_all_layers_btn.setToolTip(
            "Refine Final Quality mattes for all visible, unlocked layers (sequentially)"
        )
        sec_row.addWidget(self.refine_all_layers_btn, stretch=1)

        self.preview_matte_btn = QPushButton("Preview Matte (24f)", self)
        self.preview_matte_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.preview_matte_btn.setFixedHeight(24)
        self.preview_matte_btn.setToolTip(
            "Preview Final Quality matting on 24 frames starting from current frame (FR-F05)"
        )
        sec_row.addWidget(self.preview_matte_btn, stretch=1)
        layout.addLayout(sec_row)

        self.cancel_matte_btn = QPushButton("Cancel Matte", self)
        self.cancel_matte_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cancel_matte_btn.setProperty("variant", "danger")
        self.cancel_matte_btn.setVisible(False)
        layout.addWidget(self.cancel_matte_btn)

        self.ai_warning_label = QLabel("", self)
        self.ai_warning_label.setWordWrap(True)
        self.ai_warning_label.setProperty("callout", "danger")
        self.ai_warning_label.setVisible(False)
        layout.addWidget(self.ai_warning_label)


class ToolsPanel(QFrame):
    """Slim 48 px left SVG tool rail with live-widget aliases to TopCanvasBar & PipelineCard."""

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
    refine_all_layers_clicked = Signal()
    preview_matte_clicked = Signal()
    cancel_matte_clicked = Signal()
    matting_quality_changed = Signal(float)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        canvas_bar: TopCanvasBar | None = None,
        pipeline_card: PipelineCard | None = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("role", "panel")
        self.setFixedWidth(48)
        self.setStyleSheet(
            f"QFrame {{ background-color: {BG_SURFACE}; border: 1px solid {BORDER_SUBTLE}; "
            "border-radius: 6px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.setSpacing(6)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)

        self.point_btn = IconToolButton(
            "point",
            icon_size=18,
            button_size=34,
            tooltip="Point (+/−) [P]",
            checkable=True,
            parent=self,
        )
        self.box_btn = IconToolButton(
            "box",
            icon_size=18,
            button_size=34,
            tooltip="Box [R]",
            checkable=True,
            parent=self,
        )
        self.brush_btn = IconToolButton(
            "brush",
            icon_size=18,
            button_size=34,
            tooltip="Brush [B]",
            checkable=True,
            parent=self,
        )
        self.eraser_btn = IconToolButton(
            "eraser",
            icon_size=18,
            button_size=34,
            tooltip="Eraser [E]",
            checkable=True,
            parent=self,
        )
        self.pan_btn = IconToolButton(
            "pan",
            icon_size=18,
            button_size=34,
            tooltip="Pan [H]",
            checkable=True,
            parent=self,
        )

        for btn, mode in (
            (self.point_btn, "point"),
            (self.box_btn, "box"),
            (self.brush_btn, "brush"),
            (self.eraser_btn, "eraser"),
            (self.pan_btn, "pan"),
        ):
            self._tool_group.addButton(btn)
            btn.clicked.connect(lambda _chk=False, m=mode: self._on_tool_button(m))
            layout.addWidget(btn)
        self.point_btn.setChecked(True)
        layout.addStretch(1)

        self.canvas_bar = canvas_bar if canvas_bar is not None else TopCanvasBar()
        self.pipeline_card = pipeline_card if pipeline_card is not None else PipelineCard()

        # Live-widget aliases preserving 100% test & controller contract compatibility.
        self.click_hint_label = self.canvas_bar.click_hint_label
        self.brush_size_label = self.canvas_bar.brush_size_label
        self.brush_size_slider = self.canvas_bar.brush_size_slider
        self.brush_hardness_label = self.canvas_bar.brush_hardness_label
        self.brush_hardness_slider = self.canvas_bar.brush_hardness_slider
        self.undo_prompt_btn = self.canvas_bar.undo_prompt_btn
        self.clear_prompts_btn = self.canvas_bar.clear_prompts_btn

        self.track_backward_btn = self.pipeline_card.track_backward_btn
        self.track_btn = self.pipeline_card.track_btn
        self.track_forward_btn = self.pipeline_card.track_forward_btn
        self.cancel_track_btn = self.pipeline_card.cancel_track_btn
        self.matte_quality_combo = self.pipeline_card.matte_quality_combo
        self.refine_matte_btn = self.pipeline_card.refine_matte_btn
        self.refine_all_layers_btn = self.pipeline_card.refine_all_layers_btn
        self.preview_matte_btn = self.pipeline_card.preview_matte_btn
        self.cancel_matte_btn = self.pipeline_card.cancel_matte_btn
        self.ai_warning_label = self.pipeline_card.ai_warning_label

        self.brush_size_slider.valueChanged.connect(self._on_size_slider)
        self.brush_hardness_slider.valueChanged.connect(self._on_hardness_slider)
        self.undo_prompt_btn.clicked.connect(self.undo_prompt_clicked.emit)
        self.clear_prompts_btn.clicked.connect(self.clear_prompts_clicked.emit)
        self.track_backward_btn.clicked.connect(self.track_backward_clicked.emit)
        self.track_btn.clicked.connect(self.track_clicked.emit)
        self.track_forward_btn.clicked.connect(self.track_forward_clicked.emit)
        self.cancel_track_btn.clicked.connect(self.cancel_track_clicked.emit)
        self.refine_matte_btn.clicked.connect(self.refine_matte_clicked.emit)
        self.refine_all_layers_btn.clicked.connect(self.refine_all_layers_clicked.emit)
        self.preview_matte_btn.clicked.connect(self.preview_matte_clicked.emit)
        self.cancel_matte_btn.clicked.connect(self.cancel_matte_clicked.emit)
        self.matte_quality_combo.currentIndexChanged.connect(
            lambda: self.matting_quality_changed.emit(self.selected_matting_budget_mp())
        )

        self._ai_enabled = True
        self._clip_loaded = False
        self._tracking_active = False
        self._matting_active = False
        self._stale_matte_count = 0
        self._has_masks = False
        self._refresh_enabled()

    def _on_tool_button(self, mode: str) -> None:
        self.canvas_bar.set_tool_context(mode)  # type: ignore[arg-type]
        self.tool_selected.emit(mode)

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
        self.canvas_bar.set_tool_context(mode)

    def set_has_masks(self, has_masks: bool) -> None:
        """Elevate Refine Matte to primary accent only after masks exist."""
        flag = bool(has_masks)
        if flag == self._has_masks:
            return
        self._has_masks = flag
        if self._stale_matte_count <= 0:
            self.refine_matte_btn.setProperty("variant", "primary" if flag else "")
            self.refine_matte_btn.style().unpolish(self.refine_matte_btn)
            self.refine_matte_btn.style().polish(self.refine_matte_btn)

    def set_stale_matte_count(self, count: int) -> None:
        """Surface stale-matte count on the Refine Matte CTA."""
        new_count = max(0, int(count))
        was_stale = self._stale_matte_count > 0
        is_stale = new_count > 0
        if new_count == self._stale_matte_count and hasattr(self, "_stale_initialized"):
            return
        self._stale_initialized = True
        self._stale_matte_count = new_count
        self.refine_matte_btn.setText(
            f"Refine ({self._stale_matte_count} stale)" if is_stale else "Refine Matte"
        )
        if is_stale != was_stale or not is_stale:
            self.refine_matte_btn.setProperty("stale", is_stale)
            self.refine_matte_btn.setProperty(
                "variant", "" if is_stale else ("primary" if self._has_masks else "")
            )
            self.refine_matte_btn.style().unpolish(self.refine_matte_btn)
            self.refine_matte_btn.style().polish(self.refine_matte_btn)
            self.refine_matte_btn.setIcon(
                make_icon("sparkles", 13, SEMANTIC_WARNING if is_stale else BG_ELEVATED)
            )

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
            self.refine_all_layers_btn,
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
