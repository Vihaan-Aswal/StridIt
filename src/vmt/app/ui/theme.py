"""Global QSS dark studio theme and native Windows 11 dark titlebar helper (FR-Y09, NFR-P3)."""

from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication, QProxyStyle, QStyle, QStyleOption, QWidget

from vmt.app.ui.tokens import (
    ACCENT_HOVER,
    ACCENT_PRIMARY,
    ACCENT_SUBTLE,
    BG_ACTIVE,
    BG_APP,
    BG_CANVAS,
    BG_ELEVATED,
    BG_HOVER,
    BG_SURFACE,
    BORDER_DEFAULT,
    BORDER_STRONG,
    BORDER_SUBTLE,
    FONT_UI,
    FONT_UI_FAMILIES,
    RADIUS_MD,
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

_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_PRE_20H1 = 19


def apply_windows_dark_titlebar(widget: QWidget) -> None:
    """Enable native Windows 11/10 dark titlebar via DWM without frameless hacks."""
    if sys.platform != "win32" or os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return
    try:
        hwnd = int(widget.winId())
        if hwnd == 0:
            return
        value = ctypes.c_int(1)
        dwmapi = ctypes.windll.dwmapi
        hr = dwmapi.DwmSetWindowAttribute(
            hwnd,
            _DWMWA_USE_IMMERSIVE_DARK_MODE,
            ctypes.byref(value),
            ctypes.sizeof(value),
        )
        if hr != 0:
            dwmapi.DwmSetWindowAttribute(
                hwnd,
                _DWMWA_USE_IMMERSIVE_DARK_MODE_PRE_20H1,
                ctypes.byref(value),
                ctypes.sizeof(value),
            )
    except Exception:
        return


def build_global_stylesheet() -> str:
    """Generate the single consolidated global QSS for the studio dark theme."""
    return f"""
QMainWindow, QDialog {{
    background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    font-family: {FONT_UI};
    font-size: 12px;
}}

QWidget {{
    color: {TEXT_PRIMARY};
    font-family: {FONT_UI};
}}

QFrame[role="panel"] {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}

QFrame[role="card"] {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}

QFrame[role="bar"] {{
    background-color: {BG_SURFACE};
    border-bottom: 1px solid {BORDER_SUBTLE};
}}

/* Menu Bar & Menus */
QMenuBar {{
    background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding: 2px 4px;
    spacing: 2px;
}}

QMenuBar::item {{
    background: transparent;
    padding: 4px 8px;
    border-radius: {RADIUS_SM}px;
}}

QMenuBar::item:selected, QMenuBar::item:pressed {{
    background-color: {BG_HOVER};
}}

QMenu {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: {RADIUS_MD}px;
    padding: 4px;
}}

QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: {RADIUS_SM}px;
}}

QMenu::item:selected {{
    background-color: {BG_HOVER};
    color: {TEXT_PRIMARY};
}}

QMenu::item:disabled {{
    color: {TEXT_MUTED};
}}

QMenu::separator {{
    height: 1px;
    background-color: {BORDER_SUBTLE};
    margin: 4px 8px;
}}

/* Buttons */
QPushButton, QToolButton {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: {RADIUS_SM}px;
    padding: 4px 10px;
}}

QPushButton:hover:enabled, QToolButton:hover:enabled {{
    background-color: {BG_HOVER};
    border-color: {BORDER_STRONG};
}}

QPushButton:pressed:enabled, QToolButton:pressed:enabled {{
    background-color: {BG_ACTIVE};
}}

QPushButton:checked, QToolButton:checked {{
    background-color: {ACCENT_SUBTLE};
    border-color: {ACCENT_PRIMARY};
    color: #FFFFFF;
}}

QPushButton:disabled, QToolButton:disabled {{
    background-color: {BG_SURFACE};
    border-color: {BORDER_SUBTLE};
    color: {TEXT_MUTED};
}}

QPushButton:focus, QToolButton:focus, QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{
    border: 1px solid {ACCENT_PRIMARY};
}}

QPushButton[variant="primary"] {{
    background-color: {ACCENT_PRIMARY};
    border-color: {ACCENT_PRIMARY};
    color: #FFFFFF;
    font-weight: 600;
}}

QPushButton[variant="primary"]:hover:enabled {{
    background-color: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}

QPushButton[variant="primary"]:disabled {{
    background-color: {BG_ELEVATED};
    border-color: {BORDER_SUBTLE};
    color: {TEXT_MUTED};
}}

QPushButton[variant="danger"] {{
    background-color: {SEMANTIC_DANGER_BG};
    border-color: {SEMANTIC_DANGER};
    color: #FCA5A5;
}}

QPushButton[variant="danger"]:hover:enabled {{
    background-color: {SEMANTIC_DANGER};
    color: #FFFFFF;
}}

QPushButton[variant="subtle"], QToolButton[variant="subtle"] {{
    background-color: transparent;
    border: 1px solid transparent;
    padding: 3px 6px;
}}

QPushButton[variant="subtle"]:hover:enabled, QToolButton[variant="subtle"]:hover:enabled {{
    background-color: {BG_HOVER};
    border-color: {BORDER_SUBTLE};
}}

QPushButton[stale="true"] {{
    border: 1px solid {SEMANTIC_WARNING};
    background-color: {SEMANTIC_WARNING_BG};
    color: #FDE68A;
    font-weight: 600;
}}

/* Inputs */
QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background-color: {BG_CANVAS};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
    selection-background-color: {ACCENT_PRIMARY};
    selection-color: #FFFFFF;
}}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {BORDER_STRONG};
}}

QLineEdit:disabled, QSpinBox:disabled {{
    background-color: {BG_SURFACE};
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
}}

QComboBox {{
    background-color: {BG_CANVAS};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: {RADIUS_SM}px;
    padding: 3px 8px;
}}

QComboBox:hover:enabled {{
    border-color: {BORDER_STRONG};
}}

QComboBox::drop-down {{
    border: none;
    width: 18px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    selection-background-color: {ACCENT_SUBTLE};
    selection-color: #FFFFFF;
    outline: 0;
}}

/* Checkboxes: visible 16x16 border fixes Fusion dark-on-dark bug */
QCheckBox {{
    spacing: 8px;
    color: {TEXT_PRIMARY};
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid {BORDER_DEFAULT};
    background-color: {BG_CANVAS};
}}

QCheckBox::indicator:hover {{
    border-color: {BORDER_STRONG};
}}

QCheckBox::indicator:checked {{
    background-color: {ACCENT_PRIMARY};
    border-color: {ACCENT_PRIMARY};
}}

QCheckBox::indicator:disabled {{
    background-color: {BG_SURFACE};
    border-color: {BORDER_SUBTLE};
}}

/* Sliders */
QSlider::groove:horizontal {{
    height: 4px;
    background-color: {BORDER_DEFAULT};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background-color: {ACCENT_PRIMARY};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
    background-color: {TEXT_PRIMARY};
    border: 1px solid {BG_APP};
}}

QSlider::handle:horizontal:hover {{
    background-color: #FFFFFF;
}}

/* Scrollbars: thin 6px neutral thumb, zero arrows */
QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {BORDER_DEFAULT};
    border-radius: 3px;
    min-height: 24px;
}}

QScrollBar::handle:vertical:hover {{
    background: {BORDER_STRONG};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 7px;
    margin: 0;
}}

QScrollBar::handle:horizontal {{
    background: {BORDER_DEFAULT};
    border-radius: 3px;
    min-width: 24px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {BORDER_STRONG};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

/* Splitters */
QSplitter::handle {{
    background-color: {BORDER_SUBTLE};
}}

QSplitter::handle:horizontal {{
    width: 2px;
}}

QSplitter::handle:hover {{
    background-color: {ACCENT_PRIMARY};
}}

/* Progress Bar */
QProgressBar {{
    background-color: {BG_CANVAS};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 3px;
    height: 8px;
    text-align: center;
    color: {TEXT_SECONDARY};
    font-size: 10px;
}}

QProgressBar::chunk {{
    background-color: {ACCENT_PRIMARY};
    border-radius: 2px;
}}

/* GroupBox */
QGroupBox {{
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
    margin-top: 8px;
    padding-top: 8px;
    font-weight: 600;
    color: {TEXT_SECONDARY};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}}

/* ToolTip */
QToolTip {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_STRONG};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
    font-size: 11px;
}}

/* Status Bar */
QStatusBar {{
    background-color: {BG_APP};
    color: {TEXT_SECONDARY};
    border-top: 1px solid {BORDER_SUBTLE};
}}

QStatusBar::item {{
    border: none;
}}

/* Semantic Callout & Pill Helpers */
QLabel[callout="warning"] {{
    background-color: {SEMANTIC_WARNING_BG};
    color: #FDE68A;
    border: 1px solid {SEMANTIC_WARNING};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
}}

QLabel[callout="danger"] {{
    background-color: {SEMANTIC_DANGER_BG};
    color: #FCA5A5;
    border: 1px solid {SEMANTIC_DANGER};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
}}

QLabel[callout="success"] {{
    background-color: {SEMANTIC_SUCCESS_BG};
    color: #86EFAC;
    border: 1px solid {SEMANTIC_SUCCESS};
    border-radius: {RADIUS_SM}px;
    padding: 4px 8px;
}}

QLabel[role="section-title"] {{
    color: {TEXT_SECONDARY};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
}}

QLabel[role="muted"] {{
    color: {TEXT_SECONDARY};
    font-size: 11px;
}}
"""


class _StudioProxyStyle(QProxyStyle):
    """Fusion proxy style that paints crisp anti-aliased vector combo chevrons."""

    def drawPrimitive(
        self,
        element: QStyle.PrimitiveElement,
        option: QStyleOption,
        painter: QPainter,
        widget: QWidget | None = None,
    ) -> None:
        if element == QStyle.PrimitiveElement.PE_IndicatorArrowDown:
            rect = option.rect
            cx = rect.x() + rect.width() * 0.5
            cy = rect.y() + rect.height() * 0.5
            enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
            color = QColor(TEXT_SECONDARY if enabled else TEXT_MUTED)
            painter.save()
            try:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                pen = QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.drawPolyline(
                    [
                        QPointF(cx - 3.5, cy - 1.5),
                        QPointF(cx, cy + 2.0),
                        QPointF(cx + 3.5, cy - 1.5),
                    ]
                )
            finally:
                painter.restore()
            return
        super().drawPrimitive(element, option, painter, widget)


def apply_theme(app: QApplication) -> None:
    """Apply the neutral achromatic studio theme and global stylesheet."""
    app.setStyle(_StudioProxyStyle("Fusion"))

    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG_APP))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Base, QColor(BG_CANVAS))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(BG_ELEVATED))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(BG_ELEVATED))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(TEXT_MUTED))
    palette.setColor(QPalette.ColorRole.Button, QColor(BG_ELEVATED))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT_PRIMARY))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT_PRIMARY))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(TEXT_MUTED))
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(TEXT_MUTED)
    )
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(TEXT_MUTED)
    )
    app.setPalette(palette)

    font = QFont()
    font.setFamilies(list(FONT_UI_FAMILIES))
    font.setPointSize(9)
    app.setFont(font)

    app.setStyleSheet(build_global_stylesheet())
