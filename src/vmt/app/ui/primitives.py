"""Reusable studio UI primitives and global ergonomic guards (FR-Y09, NFR-P3, T-U01)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)

from vmt.app.ui.icons import make_icon
from vmt.app.ui.tokens import (
    ACCENT_PRIMARY,
    ACCENT_SUBTLE,
    BG_ELEVATED,
    BG_HOVER,
    BG_SURFACE,
    BORDER_DEFAULT,
    BORDER_STRONG,
    BORDER_SUBTLE,
    FONT_MONO_FAMILIES,
    RADIUS_SM,
    SEMANTIC_DANGER,
    SEMANTIC_DANGER_BG,
    SEMANTIC_SUCCESS,
    SEMANTIC_SUCCESS_BG,
    SEMANTIC_WARNING,
    SEMANTIC_WARNING_BG,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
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
    f"QToolButton {{ background-color: {BG_ELEVATED}; border: 1px solid {BORDER_SUBTLE}; "
    f"border-radius: {RADIUS_SM}px; padding: 0px; }}\n"
    f"QToolButton:hover:enabled {{ background-color: {BG_HOVER}; "
    f"border-color: {BORDER_STRONG}; }}\n"
    f"QToolButton:checked {{ background-color: {ACCENT_SUBTLE}; "
    f"border: 1px solid {ACCENT_PRIMARY}; }}\n"
    f"QToolButton:disabled {{ background-color: {BG_SURFACE}; border-color: {BORDER_SUBTLE}; }}"
)


class IconToolButton(QToolButton):
    """Focus-free SVG icon button for tool rails, transport, and layer controls."""

    def __init__(
        self,
        icon_name: str,
        *,
        icon_size: int = 16,
        button_size: int = 34,
        tooltip: str = "",
        checkable: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._icon_size = icon_size
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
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


class StatusPill(QLabel):
    """Compact semantic status pill (neutral/success/warning/danger/accent)."""

    clicked = Signal()

    _VARIANTS: dict[str, tuple[str, str, str]] = {
        "neutral": (BG_ELEVATED, TEXT_SECONDARY, BORDER_DEFAULT),
        "success": (SEMANTIC_SUCCESS_BG, "#86EFAC", SEMANTIC_SUCCESS),
        "warning": (SEMANTIC_WARNING_BG, "#FDE68A", SEMANTIC_WARNING),
        "danger": (SEMANTIC_DANGER_BG, "#FCA5A5", SEMANTIC_DANGER),
        "accent": (ACCENT_SUBTLE, "#BFDBFE", ACCENT_PRIMARY),
    }

    def __init__(
        self,
        text: str = "",
        *,
        variant: str = "neutral",
        clickable: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._clickable = clickable
        if clickable:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.set_variant(variant)

    def set_variant(self, variant: str) -> None:
        bg, fg, border = self._VARIANTS.get(variant, self._VARIANTS["neutral"])
        self.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {fg}; "
            f"border: 1px solid {border}; border-radius: {RADIUS_SM}px; "
            "padding: 2px 8px; font-size: 11px; }"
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
