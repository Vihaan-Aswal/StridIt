"""Styled dialog base and QMessageBox replacements (FR-Y09, NFR-P3, T-U01).

Applies native Windows 11 dark titlebar before first paint and subtle ``windowOpacity``
entrance (0.92 -> 1.0, 110 ms, skipped offscreen/pytest). Never uses QGraphicsOpacityEffect.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.icons import build_app_icon, make_icon
from vmt.app.ui.motion import animate_property
from vmt.app.ui.primitives import Divider
from vmt.app.ui.theme import apply_windows_dark_titlebar
from vmt.app.ui.tokens import (
    ANIM_FAST_MS,
    SEMANTIC_DANGER,
    SEMANTIC_WARNING,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


class StyledDialog(QDialog):
    """Base dialog with native dark titlebar, subtle opacity entrance, and clean rhythm."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str = "",
        subtitle: str = "",
    ) -> None:
        super().__init__(parent)
        self._dwm_applied = False
        self._entrance_played = False
        if title:
            self.setWindowTitle(title)
        self._subtitle_text = subtitle
        app_icon = QApplication.windowIcon()
        self.setWindowIcon(app_icon if not app_icon.isNull() else build_app_icon())

    def showEvent(self, event: QShowEvent) -> None:
        self._dwm_applied = True
        apply_windows_dark_titlebar(self)
        super().showEvent(event)
        if not self._entrance_played:
            self._entrance_played = True
            animate_property(self, b"windowOpacity", 0.92, 1.0, ANIM_FAST_MS)


class _MessageDialog(StyledDialog):
    """Internal styled replacement for QMessageBox."""

    def __init__(
        self,
        parent: QWidget | None,
        *,
        title: str,
        message: str,
        icon_name: str,
        icon_color: str,
        confirm_text: str = "OK",
        cancel_text: str | None = None,
        danger: bool = False,
        details: str | None = None,
        extra_buttons: list[tuple[str, Callable[[], object]]] | None = None,
    ) -> None:
        super().__init__(parent, title=title)
        self.setMinimumWidth(380)
        self.setMaximumWidth(560)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(12)
        icon_lbl = QLabel(self)
        icon_lbl.setPixmap(make_icon(icon_name, 22, icon_color).pixmap(22, 22))
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        header.addWidget(icon_lbl)

        text_col = QVBoxLayout()
        text_col.setSpacing(4)
        title_lbl = QLabel(title, self)
        title_lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 14px; font-weight: 600;")
        title_lbl.setWordWrap(True)
        text_col.addWidget(title_lbl)

        msg_lbl = QLabel(message, self)
        msg_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        msg_lbl.setWordWrap(True)
        msg_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        text_col.addWidget(msg_lbl)
        header.addLayout(text_col, stretch=1)
        root.addLayout(header)

        if details:
            box = QPlainTextEdit(details, self)
            box.setReadOnly(True)
            box.setMaximumHeight(160)
            root.addWidget(box)

        root.addWidget(Divider(parent=self))

        footer = QHBoxLayout()
        footer.setSpacing(8)
        if extra_buttons:
            for label, cb in extra_buttons:
                btn = QPushButton(label, self)
                btn.clicked.connect(cb)
                footer.addWidget(btn)
        footer.addStretch(1)

        if cancel_text is not None:
            cancel_btn = QPushButton(cancel_text, self)
            cancel_btn.clicked.connect(self.reject)
            footer.addWidget(cancel_btn)

        ok_btn = QPushButton(confirm_text, self)
        ok_btn.setProperty("variant", "danger" if danger else "primary")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(self.accept)
        footer.addWidget(ok_btn)
        root.addLayout(footer)


def show_warning(parent: QWidget | None, title: str, message: str) -> None:
    """Show a styled warning dialog replacing ``QMessageBox.warning``."""
    dlg = _MessageDialog(
        parent,
        title=title,
        message=message,
        icon_name="alert-triangle",
        icon_color=SEMANTIC_WARNING,
        confirm_text="OK",
    )
    dlg.exec()


def show_error(
    parent: QWidget | None,
    title: str,
    message: str,
    *,
    details: str | None = None,
) -> None:
    """Show a styled error dialog replacing ``QMessageBox.critical``."""
    dlg = _MessageDialog(
        parent,
        title=title,
        message=message,
        icon_name="alert-triangle",
        icon_color=SEMANTIC_DANGER,
        confirm_text="Close",
        details=details,
    )
    dlg.exec()


def show_confirm(
    parent: QWidget | None,
    title: str,
    message: str,
    *,
    confirm_text: str = "Confirm",
    cancel_text: str = "Cancel",
    danger: bool = False,
) -> bool:
    """Show a styled confirmation dialog replacing ``QMessageBox.question``."""
    dlg = _MessageDialog(
        parent,
        title=title,
        message=message,
        icon_name="alert-triangle",
        icon_color=SEMANTIC_DANGER if danger else SEMANTIC_WARNING,
        confirm_text=confirm_text,
        cancel_text=cancel_text,
        danger=danger,
    )
    return dlg.exec() == QDialog.DialogCode.Accepted


def show_crash(
    parent: QWidget | None,
    title: str,
    summary: str,
    traceback_text: str,
    *,
    on_copy: Callable[[], object] | None = None,
    on_open_logs: Callable[[], object] | None = None,
) -> None:
    """Show a styled crash/diagnostics dialog."""
    extras: list[tuple[str, Callable[[], object]]] = []
    if on_copy is not None:
        extras.append(("Copy Diagnostics", on_copy))
    if on_open_logs is not None:
        extras.append(("Open Logs Folder", on_open_logs))
    dlg = _MessageDialog(
        parent,
        title=title,
        message=summary,
        icon_name="alert-triangle",
        icon_color=SEMANTIC_DANGER,
        confirm_text="Close",
        details=traceback_text,
        extra_buttons=extras,
    )
    dlg.exec()
