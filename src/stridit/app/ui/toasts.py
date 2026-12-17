"""Non-blocking stacked toast notifications using paintEvent alpha fade (NFR-P3, T-U01).

Never uses QGraphicsOpacityEffect. Animates a float ``_alpha`` property painted via
``painter.setOpacity(self._alpha)`` and snaps instantaneously in offscreen/test runs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from stridit.app.ui.motion import animate_variant
from stridit.app.ui.tokens import (
    ACCENT_PRIMARY,
    ANIM_NORMAL_MS,
    BG_ELEVATED,
    BORDER_DEFAULT,
    RADIUS_LG,
    SEMANTIC_DANGER,
    SEMANTIC_SUCCESS,
    SEMANTIC_WARNING,
    TEXT_PRIMARY,
)

ToastSeverity = Literal["info", "success", "warning", "error"]

_ACCENT_BY_SEVERITY: dict[ToastSeverity, str] = {
    "info": ACCENT_PRIMARY,
    "success": SEMANTIC_SUCCESS,
    "warning": SEMANTIC_WARNING,
    "error": SEMANTIC_DANGER,
}


class ToastWidget(QWidget):
    """Single toast card with paintEvent ``_alpha`` fade and optional action button."""

    closed = Signal(object)

    def __init__(
        self,
        message: str,
        *,
        severity: ToastSeverity = "info",
        action_text: str | None = None,
        on_action: Callable[[], None] | None = None,
        duration_ms: int = 4000,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._alpha: float = 0.0
        self._accent = QColor(_ACCENT_BY_SEVERITY.get(severity, ACCENT_PRIMARY))
        self._closing = False
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMaximumWidth(420)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 12, 10)
        layout.setSpacing(10)

        self.message_label = QLabel(message, self)
        self.message_label.setWordWrap(True)
        self.message_label.setStyleSheet(f"color: {TEXT_PRIMARY}; background: transparent;")
        layout.addWidget(self.message_label, stretch=1)

        self.action_btn: QPushButton | None = None
        if action_text and on_action is not None:
            btn = QPushButton(action_text, self)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setProperty("variant", "primary")
            btn.clicked.connect(lambda: self._trigger_action(on_action))
            layout.addWidget(btn)
            self.action_btn = btn

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        if duration_ms > 0:
            self._timer.start(duration_ms)

        self.adjustSize()

    def _trigger_action(self, callback: Callable[[], None]) -> None:
        callback()
        self.dismiss()

    def _set_alpha(self, value: object) -> None:
        self._alpha = max(0.0, min(1.0, float(value)))  # type: ignore[arg-type]
        self.update()

    def show_animated(self) -> None:
        self.show()
        self.raise_()
        animate_variant(self, 0.0, 1.0, ANIM_NORMAL_MS, self._set_alpha)

    def dismiss(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._timer.stop()

        def _finish() -> None:
            self.hide()
            self.closed.emit(self)
            self.deleteLater()

        animate_variant(
            self, self._alpha, 0.0, ANIM_NORMAL_MS, self._set_alpha, on_finished=_finish
        )

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setOpacity(self._alpha)
            rect = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
            painter.setBrush(QColor(BG_ELEVATED))
            painter.setPen(QPen(QColor(BORDER_DEFAULT), 1.0))
            painter.drawRoundedRect(rect, float(RADIUS_LG), float(RADIUS_LG))

            # Left semantic accent stripe
            bar = QRectF(1.0, 4.0, 3.0, max(4.0, float(self.height()) - 8.0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(self._accent)
            painter.drawRoundedRect(bar, 1.5, 1.5)
        finally:
            painter.end()


class ToastManager(QObject):
    """Stacks non-blocking ``ToastWidget`` cards in the bottom-right corner of ``host``."""

    def __init__(self, host: QWidget, *, margin_x: int = 16, margin_bottom: int = 36) -> None:
        super().__init__(host)
        self._host = host
        self._margin_x = margin_x
        self._margin_bottom = margin_bottom
        self._toasts: list[ToastWidget] = []
        self._filter_installed = False

    def active_toasts(self) -> list[ToastWidget]:
        return list(self._toasts)

    def show_toast(
        self,
        message: str,
        *,
        severity: ToastSeverity = "info",
        action_text: str | None = None,
        on_action: Callable[[], None] | None = None,
        duration_ms: int = 4000,
    ) -> ToastWidget:
        toast = ToastWidget(
            message,
            severity=severity,
            action_text=action_text,
            on_action=on_action,
            duration_ms=duration_ms,
            parent=self._host,
        )
        toast.closed.connect(self._on_toast_closed)
        if not self._filter_installed:
            self._host.installEventFilter(self)
            self._filter_installed = True
        self._toasts.append(toast)
        while len(self._toasts) > 3:
            oldest = self._toasts.pop(0)
            oldest.dismiss()
        self._reposition()
        toast.show_animated()
        return toast

    def _on_toast_closed(self, toast: object) -> None:
        if isinstance(toast, ToastWidget) and toast in self._toasts:
            self._toasts.remove(toast)
            if not self._toasts and self._filter_installed:
                self._host.removeEventFilter(self)
                self._filter_installed = False
            self._reposition()

    def _reposition(self) -> None:
        y = self._host.height() - self._margin_bottom
        for toast in reversed(self._toasts):
            toast.adjustSize()
            w = min(max(220, toast.sizeHint().width()), max(220, self._host.width() - 32))
            h = toast.sizeHint().height()
            x = max(self._margin_x, self._host.width() - w - self._margin_x)
            y -= h
            toast.setGeometry(x, max(8, y), w, h)
            y -= 8

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._host and event.type() == QEvent.Type.Resize:
            self._reposition()
        return super().eventFilter(watched, event)
