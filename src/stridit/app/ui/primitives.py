"""Reusable studio UI primitives and global ergonomic guards (FR-Y09, NFR-P3, T-U01)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.icons import make_icon
from stridit.app.ui.tokens import (
    ACCENT_PRIMARY,
    ACCENT_SUBTLE,
    BG_ACTIVE,
    BG_CANVAS,
    BG_ELEVATED,
    BG_HOVER,
    BORDER_DEFAULT,
    BORDER_STRONG,
    BORDER_SUBTLE,
    FONT_MONO_FAMILIES,
    FONT_UI_FAMILIES,
    RADIUS_SM,
    SEMANTIC_DANGER_BG,
    SEMANTIC_DANGER_BORDER,
    SEMANTIC_INFO_BG,
    SEMANTIC_INFO_BORDER,
    SEMANTIC_SUCCESS_BG,
    SEMANTIC_SUCCESS_BORDER,
    SEMANTIC_WARNING_BG,
    SEMANTIC_WARNING_BORDER,
    TEXT_DANGER,
    TEXT_INFO,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_SUCCESS,
    TEXT_WARNING,
)


def make_mono_font(point_size: int = 9) -> QFont:
    """Return a tabular monospace font for jitter-free numeric readouts."""
    font = QFont()
    font.setFamilies(list(FONT_MONO_FAMILIES))
    font.setPointSize(point_size)
    return font


class WheelGuardFilter(QObject):
    """Ignore wheel events on sliders/combos/spinboxes unless explicitly focused."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.Wheel
            and isinstance(watched, QWidget)
            and not watched.hasFocus()
        ):
            event.ignore()
            return True
        return super().eventFilter(watched, event)


def install_wheel_guard(*widgets: QWidget) -> None:
    """Attach a ``WheelGuardFilter`` and ``StrongFocus`` policy to each widget."""
    for w in widgets:
        w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        filt = WheelGuardFilter(w)
        w.installEventFilter(filt)
        # Keep a reference on the widget so Python never GCs the filter early.
        w.setProperty("_vmt_wheel_guard_installed", True)
        w.__dict__["_vmt_wheel_guard"] = filt


class JumpSlider(QSlider):
    """QSlider with click-to-jump, smooth drag, double-click reset, and wheel guard."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        parent: QWidget | None = None,
        *,
        default_value: int | None = None,
        neutral_value: int | None = None,
    ) -> None:
        super().__init__(orientation, parent)
        self._default_value: int | None = default_value
        self._neutral_value: int | None = neutral_value
        install_wheel_guard(self)

    def set_default_value(self, value: int | None) -> None:
        self._default_value = value

    def paintEvent(self, event: QPaintEvent) -> None:
        if (
            self._neutral_value is None
            or self.orientation() != Qt.Orientation.Horizontal
            or self.maximum() <= self.minimum()
        ):
            super().paintEvent(event)
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            w = float(self.width())
            h = float(self.height())
            pad = 6.0
            track_w = max(1.0, w - 2.0 * pad)
            cy = h * 0.5
            span = float(self.maximum() - self.minimum())

            def _x_for(val: int) -> float:
                frac = max(0.0, min(1.0, (val - self.minimum()) / span))
                return pad + frac * track_w

            # Neutral full groove
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(BORDER_DEFAULT if self.isEnabled() else BORDER_SUBTLE))
            painter.drawRoundedRect(QRectF(pad, cy - 2.0, track_w, 4.0), 2.0, 2.0)

            # Accent fill strictly between neutral_value and current value
            nx = _x_for(self._neutral_value)
            vx = _x_for(self.value())
            if abs(vx - nx) >= 1.0:
                x0, x1 = (nx, vx) if vx >= nx else (vx, nx)
                painter.setBrush(QColor(ACCENT_PRIMARY if self.isEnabled() else BORDER_DEFAULT))
                painter.drawRoundedRect(QRectF(x0, cy - 2.0, x1 - x0, 4.0), 2.0, 2.0)

            # Handle
            painter.setBrush(QColor(TEXT_PRIMARY if self.isEnabled() else TEXT_MUTED))
            painter.drawEllipse(QRectF(vx - 5.5, cy - 5.5, 11.0, 11.0))
        finally:
            painter.end()

    def _value_for_pos(self, event: QMouseEvent) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderGroove,
            self,
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider,
            opt,
            QStyle.SubControl.SC_SliderHandle,
            self,
        )
        if self.orientation() == Qt.Orientation.Horizontal:
            span = max(1, groove.width() - handle.width())
            pos = int(event.position().x()) - groove.x() - handle.width() // 2
            return int(
                QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), pos, span, opt.upsideDown
                )
            )
        span = max(1, groove.height() - handle.height())
        pos = int(event.position().y()) - groove.y() - handle.height() // 2
        return int(
            QStyle.sliderValueFromPosition(
                self.minimum(), self.maximum(), pos, span, not opt.upsideDown
            )
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(self._value_for_pos(event))
            self.setSliderDown(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.isSliderDown() and (event.buttons() & Qt.MouseButton.LeftButton):
            self.setValue(self._value_for_pos(event))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._default_value is not None:
            self.setValue(self._default_value)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


_ICON_TOOL_BTN_STYLE = (
    f"QToolButton {{ background-color: transparent; border: none; "
    f"border-radius: {RADIUS_SM}px; padding: 0px; }}\n"
    f"QToolButton:hover:enabled {{ background-color: {BG_HOVER}; border: none; }}\n"
    f"QToolButton:pressed:enabled {{ background-color: {BG_ACTIVE}; border: none; }}\n"
    f"QToolButton:checked {{ background-color: {ACCENT_SUBTLE}; border: none; }}\n"
    "QToolButton:disabled { background-color: transparent; border: none; }"
)


class IconToolButton(QToolButton):
    """Borderless ghost SVG icon button for tool rails, transport, and layer controls."""

    def __init__(
        self,
        icon_name: str,
        *,
        icon_size: int = 16,
        button_size: int = 34,
        tooltip: str = "",
        text: str = "",
        checkable: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._icon_size = icon_size
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        if text:
            self.setText(text)
        self.setCheckable(checkable)
        self.setFixedSize(button_size, button_size)
        self.setIconSize(QSize(icon_size, icon_size))
        self.setIcon(make_icon(icon_name, icon_size))
        if tooltip:
            self.setToolTip(tooltip)
        self.setStyleSheet(_ICON_TOOL_BTN_STYLE)

    def set_icon_name(self, icon_name: str, *, color_hex: str = TEXT_PRIMARY) -> None:
        self._icon_name = icon_name
        self.setIcon(make_icon(icon_name, self._icon_size, color_hex))


class SegmentedControl(QFrame):
    """Single-container segmented pill control with zero inner double-borders."""

    changed = Signal(str)

    def __init__(
        self,
        items: Sequence[tuple[str, str]],
        *,
        default_key: str | None = None,
        button_height: int = 24,
        accent_active: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("segmentedControl")
        self.setStyleSheet(
            f"QFrame#segmentedControl {{ background-color: {BG_CANVAS}; "
            f"border: 1px solid {BORDER_SUBTLE}; border-radius: {RADIUS_SM}px; }}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        active_bg = ACCENT_SUBTLE if accent_active else BG_ELEVATED
        btn_style = (
            f"QPushButton {{ background-color: transparent; border: none; "
            f"border-radius: {RADIUS_SM - 1}px; color: {TEXT_SECONDARY}; "
            "padding: 2px 10px; font-size: 11px; font-weight: 500; }\n"
            f"QPushButton:hover:enabled {{ background-color: {BG_HOVER}; "
            f"color: {TEXT_PRIMARY}; border: none; }}\n"
            f"QPushButton:checked {{ background-color: {active_bg}; "
            "color: #FFFFFF; font-weight: 600; border: none; }\n"
            f"QPushButton:disabled {{ color: {TEXT_MUTED}; background: transparent; }}"
        )

        # Measure with the active :checked font weight so toggling tabs never clips
        # or shifts button widths at 100%, 125%, 150%, or 200% DPI.
        active_font = QFont()
        active_font.setFamilies(list(FONT_UI_FAMILIES))
        active_font.setPixelSize(11)
        active_font.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetrics(active_font)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        self._current_key: str = ""

        for key, label in items:
            btn = QPushButton(label, self)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCheckable(True)
            btn.setFixedHeight(button_height)
            text_w = max(fm.horizontalAdvance(label), fm.boundingRect(label).width())
            btn.setMinimumWidth(math.ceil(text_w) + 22)
            btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
            btn.setStyleSheet(btn_style)
            btn.clicked.connect(lambda _c=False, k=key: self._on_button_clicked(k))
            self._group.addButton(btn)
            self._buttons[key] = btn
            layout.addWidget(btn)

        initial = default_key if default_key in self._buttons else (items[0][0] if items else "")
        if initial:
            self.set_current(initial, emit=False)

    def _on_button_clicked(self, key: str) -> None:
        if key == self._current_key:
            return
        self._current_key = key
        self.changed.emit(key)

    def set_current(self, key: str, *, emit: bool = False) -> bool:
        btn = self._buttons.get(key)
        if btn is None:
            return False
        changed = key != self._current_key
        self._current_key = key
        if not btn.isChecked():
            btn.setChecked(True)
        if emit and changed:
            self.changed.emit(key)
        return True

    def current_key(self) -> str:
        return self._current_key

    def button(self, key: str) -> QPushButton | None:
        return self._buttons.get(key)

    def buttons(self) -> dict[str, QPushButton]:
        return dict(self._buttons)


def _split_shortcut_tokens(shortcut: str) -> list[str]:
    """Split a shortcut string like ``Ctrl+Shift+O`` or ``Ctrl++`` into keycap tokens."""
    text = shortcut.strip()
    if not text:
        return []
    if text == "+":
        return ["+"]
    tokens: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "+":
            if buf:
                tokens.append("".join(buf).strip())
                buf = []
                # Handle trailing literal '+' (e.g. "Ctrl++")
                if i + 1 == n - 1 and text[i + 1] == "+":
                    tokens.append("+")
                    break
            else:
                tokens.append("+")
        else:
            buf.append(ch)
        i += 1
    if buf:
        tokens.append("".join(buf).strip())
    return [t for t in tokens if t]


class KeycapBadge(QLabel):
    """Monospace keyboard shortcut chip with subtle bottom bevel."""

    def __init__(self, key_text: str, parent: QWidget | None = None) -> None:
        super().__init__(key_text, parent)
        self.setFont(make_mono_font(8))
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet(
            f"QLabel {{ background-color: {BG_ELEVATED}; color: {TEXT_PRIMARY}; "
            f"border: 1px solid {BORDER_DEFAULT}; border-bottom: 2px solid {BORDER_STRONG}; "
            f"border-radius: {RADIUS_SM}px; padding: 1px 6px; font-size: 11px; }}"
        )


class KeycapSequence(QWidget):
    """Horizontal row of ``KeycapBadge`` chips separated by muted ``+`` glyphs."""

    def __init__(self, shortcut: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tokens: list[str] = _split_shortcut_tokens(shortcut)
        self.badges: list[KeycapBadge] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        for idx, tok in enumerate(self.tokens):
            if idx > 0:
                sep = QLabel("+", self)
                sep.setStyleSheet(
                    f"color: {TEXT_MUTED}; font-size: 10px; background: transparent; border: none;"
                )
                layout.addWidget(sep)
            badge = KeycapBadge(tok, self)
            self.badges.append(badge)
            layout.addWidget(badge)
        layout.addStretch(1)


class SectionDivider(QWidget):
    """Borderless hairline section header replacing QGroupBox legends."""

    def __init__(
        self,
        title: str,
        *,
        top_hairline: bool = True,
        action_widget: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 4 if top_hairline else 0, 0, 2)
        outer.setSpacing(6)

        self._hairline: Divider | None = None
        if top_hairline:
            self._hairline = Divider(Qt.Orientation.Horizontal, self)
            outer.addWidget(self._hairline)

        self._row = QHBoxLayout()
        self._row.setContentsMargins(0, 0, 0, 0)
        self._row.setSpacing(6)

        self.title_label = QLabel(title.upper(), self)
        self.title_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 10px; font-weight: 600; "
            "letter-spacing: 0.06em; background: transparent; border: none;"
        )
        self._row.addWidget(self.title_label)
        self._row.addStretch(1)

        self._action_widget: QWidget | None = None
        if action_widget is not None:
            self.set_action_widget(action_widget)

        outer.addLayout(self._row)

    def set_title(self, title: str) -> None:
        self.title_label.setText(title.upper())

    def set_action_widget(self, widget: QWidget) -> None:
        if self._action_widget is not None:
            self._row.removeWidget(self._action_widget)
            self._action_widget.setParent(None)
        self._action_widget = widget
        self._row.addWidget(widget)


class StatusPill(QLabel):
    """Compact semantic status pill (neutral/ready/success/warning/danger/info/accent)."""

    clicked = Signal()

    _VARIANTS: dict[str, tuple[str, str, str]] = {
        "neutral": (BG_ELEVATED, TEXT_SECONDARY, BORDER_DEFAULT),
        "ready": (SEMANTIC_SUCCESS_BG, TEXT_SUCCESS, SEMANTIC_SUCCESS_BORDER),
        "success": (SEMANTIC_SUCCESS_BG, TEXT_SUCCESS, SEMANTIC_SUCCESS_BORDER),
        "warning": (SEMANTIC_WARNING_BG, TEXT_WARNING, SEMANTIC_WARNING_BORDER),
        "danger": (SEMANTIC_DANGER_BG, TEXT_DANGER, SEMANTIC_DANGER_BORDER),
        "info": (SEMANTIC_INFO_BG, TEXT_INFO, SEMANTIC_INFO_BORDER),
        "accent": (SEMANTIC_INFO_BG, TEXT_INFO, SEMANTIC_INFO_BORDER),
    }

    def __init__(
        self,
        text: str = "",
        *,
        variant: str = "neutral",
        clickable: bool = False,
        show_dot: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        self._base_text = text
        self._show_dot = show_dot
        super().__init__(self._format_text(text, show_dot), parent)
        self._clickable = clickable
        self._variant = variant
        if clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_variant(variant)

    @staticmethod
    def _format_text(text: str, show_dot: bool) -> str:
        return f"● {text}" if (show_dot and text) else text

    def set_pill_text(self, text: str) -> None:
        self._base_text = text
        self.setText(self._format_text(text, self._show_dot))

    def set_variant(self, variant: str) -> None:
        self._variant = variant
        bg, fg, border = self._VARIANTS.get(variant, self._VARIANTS["neutral"])
        self.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {fg}; "
            f"border: 1px solid {border}; border-radius: {RADIUS_SM}px; "
            "padding: 2px 9px; font-size: 11px; font-weight: 500; }"
        )

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._clickable and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class SectionHeader(QWidget):
    """Collapsible uppercase section header with chevron SVG icon."""

    toggled = Signal(bool)  # True when expanded, False when collapsed

    def __init__(
        self,
        title: str,
        *,
        collapsed: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._collapsed = collapsed
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)

        self._btn = QPushButton(title.upper(), self)
        self._btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn.setFlat(True)
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.setIconSize(QSize(12, 12))
        self._btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {TEXT_SECONDARY}; "
            "font-size: 11px; font-weight: 600; text-align: left; padding: 2px 0px; }\n"
            f"QPushButton:hover {{ color: {TEXT_PRIMARY}; }}"
        )
        self._btn.clicked.connect(self.toggle)
        layout.addWidget(self._btn, stretch=1)
        self._sync_icon()

    def is_collapsed(self) -> bool:
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        if self._collapsed == collapsed:
            return
        self._collapsed = collapsed
        self._sync_icon()
        self.toggled.emit(not self._collapsed)

    def toggle(self) -> None:
        self.set_collapsed(not self._collapsed)

    def _sync_icon(self) -> None:
        icon_name = "chevron-right" if self._collapsed else "chevron-down"
        self._btn.setIcon(make_icon(icon_name, 12, TEXT_MUTED))


class Divider(QFrame):
    """1 px neutral hairline divider."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if orientation == Qt.Orientation.Horizontal:
            self.setFixedHeight(1)
        else:
            self.setFixedWidth(1)
        self.setStyleSheet(f"background-color: {BORDER_SUBTLE}; border: none;")
