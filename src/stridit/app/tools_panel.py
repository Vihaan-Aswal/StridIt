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

from stridit.app.ui.icons import make_icon
from stridit.app.ui.primitives import (
    Divider,
    IconToolButton,
    JumpSlider,
    SectionDivider,
    SegmentedControl,
    install_wheel_guard,
    make_mono_font,
)
from stridit.app.ui.tokens import (
    BG_SURFACE,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_WARNING,
)
from stridit.app.viewer import ToolMode

_QC_MODES: tuple[tuple[str, str], ...] = (
    ("fill", "Overlay"),
    ("outline", "Outline"),
    ("matte", "Alpha"),
    ("checkerboard", "Checker"),
    ("green", "Green"),
    ("magenta", "Magenta"),
    ("source", "Original"),
)


class TopCanvasBar(QFrame):
    """34 px contextual bar above the workspace splitter: tool options (left) + QC/Zoom (right)."""

    display_mode_selected = Signal(str)
    overlay_opacity_changed = Signal(float)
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

        # Left: Contextual active-tool options (verbose hint kept for tooltips & test contract)
        self.click_hint_label = QLabel(
            "Point (+/−): L-click/drag = Add · R-click/drag = Remove",
            self,
        )
        self.click_hint_label.setProperty("role", "muted")
        self.click_hint_label.setVisible(False)
        layout.addWidget(self.click_hint_label)

        self.undo_prompt_btn = QPushButton("Undo", self)
        self.undo_prompt_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.undo_prompt_btn.setProperty("variant", "ghost")
        self.undo_prompt_btn.setFixedHeight(24)
        self.undo_prompt_btn.setToolTip("Undo last prompt on current frame")
        layout.addWidget(self.undo_prompt_btn)

        self.clear_prompts_btn = QPushButton("Clear", self)
        self.clear_prompts_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.clear_prompts_btn.setProperty("variant", "ghost")
        self.clear_prompts_btn.setFixedHeight(24)
        self.clear_prompts_btn.setToolTip("Clear all prompts on current frame")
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
        self.brush_size_slider.setFixedWidth(72)
        self.brush_size_slider.setToolTip("Brush size ([ / ] to adjust, double-click to reset)")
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
        self.brush_hardness_slider.setFixedWidth(72)
        self.brush_hardness_slider.setToolTip(
            "Brush hardness (Shift+[ / ] to adjust, double-click to reset)"
        )
        brush_row.addWidget(self.brush_hardness_slider)

        self._brush_container.setVisible(False)
        layout.addWidget(self._brush_container)

        self.locked_banner = QLabel("", self)
        self.locked_banner.setProperty("callout", "warning")
        self.locked_banner.setVisible(False)
        layout.addWidget(self.locked_banner)

        layout.addStretch(1)

        # Right: Single unified SegmentedControl for the 7 Matte QC Backdrop Modes
        self.qc_segmented = SegmentedControl(
            _QC_MODES,
            default_key="fill",
            button_height=22,
            accent_active=True,
            parent=self,
        )
        self.qc_segmented.changed.connect(self._on_qc_mode_changed)
        self.qc_buttons: dict[str, QPushButton] = self.qc_segmented.buttons()
        for mode_key, label in _QC_MODES:
            btn = self.qc_buttons.get(mode_key)
            if btn is not None:
                btn.setToolTip(f"Display mode: {label} (M to cycle, hold \\ for Original)")
        layout.addWidget(self.qc_segmented)

        # Compact Overlay Opacity control (visible in Overlay / fill mode)
        self._opacity_container = QWidget(self)
        opacity_row = QHBoxLayout(self._opacity_container)
        opacity_row.setContentsMargins(2, 0, 0, 0)
        opacity_row.setSpacing(4)

        opacity_icon = QLabel(self._opacity_container)
        opacity_icon.setPixmap(make_icon("opacity", 13, TEXT_SECONDARY).pixmap(13, 13))
        opacity_icon.setToolTip("Overlay opacity")
        opacity_row.addWidget(opacity_icon)

        self.overlay_opacity_slider = JumpSlider(
            Qt.Orientation.Horizontal, self._opacity_container, default_value=45
        )
        self.overlay_opacity_slider.setRange(15, 90)
        self.overlay_opacity_slider.setValue(45)
        self.overlay_opacity_slider.setFixedWidth(68)
        self.overlay_opacity_slider.setToolTip("Overlay opacity (double-click to reset to 45%)")
        self.overlay_opacity_slider.valueChanged.connect(self._on_opacity_slider_changed)
        opacity_row.addWidget(self.overlay_opacity_slider)

        self.overlay_opacity_label = QLabel("45%", self._opacity_container)
        self.overlay_opacity_label.setFont(make_mono_font(8))
        self.overlay_opacity_label.setStyleSheet(f"color: {TEXT_SECONDARY};")
        self.overlay_opacity_label.setFixedWidth(30)
        opacity_row.addWidget(self.overlay_opacity_label)
        layout.addWidget(self._opacity_container)

        layout.addWidget(Divider(Qt.Orientation.Vertical, self))

        # Borderless Ghost Zoom Cluster: [ - ] [ Fit 74% ] [ + ] [ 1:1 ]
        self.zoom_out_btn = IconToolButton(
            "zoom-out", icon_size=13, button_size=24, tooltip="Zoom Out (Ctrl+-)", parent=self
        )
        self.zoom_out_btn.clicked.connect(self.zoom_out_clicked.emit)
        layout.addWidget(self.zoom_out_btn)

        self.zoom_fit_btn = QPushButton("Fit", self)
        self.zoom_fit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_fit_btn.setProperty("variant", "ghost")
        self.zoom_fit_btn.setFont(make_mono_font(8))
        self.zoom_fit_btn.setFixedHeight(24)
        self.zoom_fit_btn.setMinimumWidth(52)
        self.zoom_fit_btn.setToolTip("Zoom Fit (F / Ctrl+0)")
        self.zoom_fit_btn.clicked.connect(self.zoom_fit_clicked.emit)
        layout.addWidget(self.zoom_fit_btn)

        self.zoom_out_btn.setAccessibleName("Zoom out")
        self.zoom_in_btn = IconToolButton(
            "zoom-in", icon_size=13, button_size=24, tooltip="Zoom In (Ctrl+=)", parent=self
        )
        self.zoom_in_btn.clicked.connect(self.zoom_in_clicked.emit)
        layout.addWidget(self.zoom_in_btn)

        self.zoom_100_btn = QPushButton("1:1", self)
        self.zoom_100_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.zoom_100_btn.setProperty("variant", "ghost")
        self.zoom_100_btn.setFont(make_mono_font(8))
        self.zoom_100_btn.setFixedSize(30, 24)
        self.zoom_100_btn.setToolTip("Zoom 100% (1)")
        self.zoom_100_btn.clicked.connect(self.zoom_100_clicked.emit)
        layout.addWidget(self.zoom_100_btn)

    def _on_qc_mode_changed(self, mode: str) -> None:
        self._opacity_container.setVisible(mode == "fill")
        self.display_mode_selected.emit(mode)

    def _on_opacity_slider_changed(self, value: int) -> None:
        self.overlay_opacity_label.setText(f"{value}%")
        self.overlay_opacity_changed.emit(value / 100.0)

    def set_overlay_opacity(self, opacity: float) -> None:
        pct = max(15, min(90, round(float(opacity) * 100.0)))
        self.overlay_opacity_slider.blockSignals(True)
        self.overlay_opacity_slider.setValue(pct)
        self.overlay_opacity_slider.blockSignals(False)
        self.overlay_opacity_label.setText(f"{pct}%")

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
        self.qc_segmented.set_current(mode, emit=False)
        self._opacity_container.setVisible(mode == "fill")

    def set_zoom_display(self, zoom: float, is_fit: bool) -> None:
        pct = round(zoom * 100)
        text = f"Fit {pct}%" if is_fit else f"{pct}%"
        if self.zoom_fit_btn.text() != text:
            self.zoom_fit_btn.setText(text)

    def set_locked_layer_notice(self, layer_name: str | None) -> None:
        if layer_name:
            self.locked_banner.setText(f"Layer '{layer_name}' is locked")
            self.locked_banner.setVisible(True)
        else:
            self.locked_banner.setVisible(False)


class PipelineCard(QFrame):
    """Flat pinned top section in the Right Studio Dock (~130 px, never scrolls away)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(5)

        layout.addWidget(SectionDivider("Pipeline", top_hairline=False, parent=self))

        # Row 1: Cohesive Track Row (◀ | Track (T) | ▶) with crisp icon contrast
        track_row = QHBoxLayout()
        track_row.setContentsMargins(0, 0, 0, 0)
        track_row.setSpacing(2)

        self.track_backward_btn = QToolButton(self)
        self.track_backward_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_backward_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.track_backward_btn.setProperty("variant", "ghost")
        self.track_backward_btn.setText("◀")
        self.track_backward_btn.setIcon(make_icon("track-back", 14, TEXT_PRIMARY))
        self.track_backward_btn.setIconSize(QSize(14, 14))
        self.track_backward_btn.setFixedSize(26, 26)
        self.track_backward_btn.setToolTip(
            "Track Backward from current frame (Shift+T) — stops at locked keys / scene cuts"
        )
        track_row.addWidget(self.track_backward_btn)

        self.track_btn = QPushButton("Track (T)", self)
        self.track_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_btn.setProperty("variant", "primary")
        self.track_btn.setFixedHeight(26)
        self.track_btn.setToolTip(
            "Smart bidirectional track from current frame across active I/O range "
            "(or full clip), stopping at locked keys / scene cuts"
        )
        track_row.addWidget(self.track_btn, stretch=1)

        self.track_forward_btn = QToolButton(self)
        self.track_forward_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.track_forward_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.track_forward_btn.setProperty("variant", "ghost")
        self.track_forward_btn.setText("▶")
        self.track_forward_btn.setIcon(make_icon("track-forward", 14, TEXT_PRIMARY))
        self.track_forward_btn.setIconSize(QSize(14, 14))
        self.track_forward_btn.setFixedSize(26, 26)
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

        # Row 2: Full-width humanized Quality selector (preserving 0.42/0.94/2.07 data)
        self.matte_quality_combo = QComboBox(self)
        self.matte_quality_combo.addItem("Fast (720p)", 0.42)
        self.matte_quality_combo.addItem("Balanced (1080p)", 0.94)
        self.matte_quality_combo.addItem("Full Detail (Native)", 2.07)
        self.matte_quality_combo.setToolTip(
            "Controls soft-matte processing resolution: Fast uses the least VRAM and time; "
            "Full Detail preserves the finest hair edges."
        )
        install_wheel_guard(self.matte_quality_combo)
        layout.addWidget(self.matte_quality_combo)

        # Row 3: Full-width Refine Matte CTA with crisp icon contrast
        self.refine_matte_btn = QPushButton("Refine Matte", self)
        self.refine_matte_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refine_matte_btn.setIcon(make_icon("sparkles", 13, TEXT_PRIMARY))
        self.refine_matte_btn.setIconSize(QSize(13, 13))
        self.refine_matte_btn.setFixedHeight(26)
        self.refine_matte_btn.setToolTip("Refine Final Quality matte for active layer (Ctrl+R)")
        layout.addWidget(self.refine_matte_btn)

        # Row 4: Compact ghost secondary matting actions
        sec_row = QHBoxLayout()
        sec_row.setContentsMargins(0, 0, 0, 0)
        sec_row.setSpacing(4)

        self.refine_all_layers_btn = QPushButton("Refine All", self)
        self.refine_all_layers_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.refine_all_layers_btn.setProperty("variant", "ghost")
        self.refine_all_layers_btn.setFixedHeight(22)
        self.refine_all_layers_btn.setToolTip(
            "Refine Final Quality mattes for all visible, unlocked layers (sequentially)"
        )
        sec_row.addWidget(self.refine_all_layers_btn, stretch=1)

        self.preview_matte_btn = QPushButton("Preview Matte (24f)", self)
        self.preview_matte_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.preview_matte_btn.setProperty("variant", "ghost")
        self.preview_matte_btn.setFixedHeight(22)
        self.preview_matte_btn.setToolTip(
            "Preview Final Quality matting on 24 frames starting from current frame"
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
        self.setObjectName("toolRail")
        self.setProperty("role", "panel")
        self.setFixedWidth(48)
        self.setStyleSheet(
            f"QFrame#toolRail {{ background-color: {BG_SURFACE}; border: none; "
            f"border-right: 1px solid {BORDER_SUBTLE}; border-radius: 0px; }}"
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

        self.point_btn.setAccessibleName("Point prompt tool")
        self.box_btn.setAccessibleName("Box prompt tool")
        self.brush_btn.setAccessibleName("Brush mask tool")
        self.eraser_btn.setAccessibleName("Eraser mask tool")
        self.pan_btn.setAccessibleName("Pan canvas tool")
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
            self.refine_matte_btn.setIcon(
                make_icon("sparkles", 13, "#FFFFFF" if flag else TEXT_PRIMARY)
            )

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
            icon_color = (
                TEXT_WARNING if is_stale else ("#FFFFFF" if self._has_masks else TEXT_PRIMARY)
            )
            self.refine_matte_btn.setIcon(make_icon("sparkles", 13, icon_color))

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
        if not self._clip_loaded:
            no_clip_tip = "Open a video clip first"
            self.track_btn.setToolTip(no_clip_tip)
            self.track_backward_btn.setToolTip(no_clip_tip)
            self.track_forward_btn.setToolTip(no_clip_tip)
            self.refine_matte_btn.setToolTip(no_clip_tip)
            self.refine_all_layers_btn.setToolTip(no_clip_tip)
            self.preview_matte_btn.setToolTip(no_clip_tip)
        elif not self._ai_enabled:
            no_ai_tip = "Supported NVIDIA GPU (>= 4 GB VRAM, driver >= 560.94) required for AI"
            self.track_btn.setToolTip(no_ai_tip)
            self.track_backward_btn.setToolTip(no_ai_tip)
            self.track_forward_btn.setToolTip(no_ai_tip)
            self.refine_matte_btn.setToolTip(no_ai_tip)
            self.refine_all_layers_btn.setToolTip(no_ai_tip)
            self.preview_matte_btn.setToolTip(no_ai_tip)
        else:
            self.track_btn.setToolTip("Smart bidirectional track from current frame (T)")
            self.track_backward_btn.setToolTip("Track backward from current frame (Shift+T)")
            self.track_forward_btn.setToolTip("Track forward from current frame (Alt+T)")
            self.refine_matte_btn.setToolTip("Refine Final Quality matte for active layer (Ctrl+R)")
            self.refine_all_layers_btn.setToolTip(
                "Refine Final Quality mattes for all visible, unlocked layers (sequentially)"
            )
            self.preview_matte_btn.setToolTip(
                "Preview Final Quality matting on 24 frames starting from current frame"
            )
