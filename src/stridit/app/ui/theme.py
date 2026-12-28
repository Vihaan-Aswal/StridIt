"""Global QSS dark studio theme and native Windows 11 dark titlebar helper (FR-Y09, NFR-P3)."""

from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from stridit.app.ui.icons import render_icon_pixmap
from stridit.app.ui.tokens import (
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
    SEMANTIC_DANGER_BORDER,
    SEMANTIC_SUCCESS,
    SEMANTIC_SUCCESS_BG,
    SEMANTIC_SUCCESS_BORDER,
    SEMANTIC_WARNING,
    SEMANTIC_WARNING_BG,
    SEMANTIC_WARNING_BORDER,
    TEXT_DANGER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_SUCCESS,
    TEXT_WARNING,
)
from stridit.core.paths import get_data_root

_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_PRE_20H1 = 19
_DWMWA_BORDER_COLOR = 34
_DWMWA_CAPTION_COLOR = 35
_DWMWA_TEXT_COLOR = 36

_DWM_CAPTION_COLORREF = 0x00181818
_DWM_TEXT_COLORREF = 0x00EBEBEB
_DWM_BORDER_COLORREF = 0x002A2A2A


def _ensure_qss_indicator_icons() -> dict[str, str]:
    """Render crisp 24x24 QSS indicator PNGs once into ``get_data_root()/ui_cache``."""
    urls: dict[str, str] = {}
    try:
        cache_dir = get_data_root() / "ui_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        specs = (
            ("chevron_down", "chevron-down", TEXT_SECONDARY),
            ("chevron_up", "chevron-up", TEXT_SECONDARY),
            ("check_white", "check", "#FFFFFF"),
        )
        for key, icon_name, color in specs:
            out_path = cache_dir / f"{key}.png"
            if not out_path.is_file():
                pm = render_icon_pixmap(icon_name, 24, color, 1.0)
                pm.save(str(out_path), "PNG")
            if out_path.is_file():
                urls[key] = out_path.as_posix()
    except Exception:
        return {}
    return urls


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
        for attr, colorref in (
            (_DWMWA_CAPTION_COLOR, _DWM_CAPTION_COLORREF),
            (_DWMWA_TEXT_COLOR, _DWM_TEXT_COLORREF),
            (_DWMWA_BORDER_COLOR, _DWM_BORDER_COLORREF),
        ):
            c_val = ctypes.c_uint32(colorref)
            dwmapi.DwmSetWindowAttribute(
                hwnd,
                attr,
                ctypes.byref(c_val),
                ctypes.sizeof(c_val),
            )
    except Exception:
        return


def build_global_stylesheet() -> str:
    """Generate the single consolidated global QSS for the studio dark theme."""
    icons = _ensure_qss_indicator_icons()
    down_url = f"image: url({icons['chevron_down']});" if "chevron_down" in icons else ""
    up_url = f"image: url({icons['chevron_up']});" if "chevron_up" in icons else ""
    check_url = f"image: url({icons['check_white']});" if "check_white" in icons else ""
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
    border: none;
    border-radius: 0px;
}}

QFrame[role="card"] {{
    background-color: {BG_ELEVATED};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
}}

QFrame[role="bar"] {{
    background-color: {BG_SURFACE};
    border: none;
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
    background-color: {BG_ELEVATED};
    border: 1px solid {SEMANTIC_DANGER_BORDER};
    color: {TEXT_DANGER};
}}

QPushButton[variant="danger"]:hover:enabled {{
    background-color: {SEMANTIC_DANGER_BG};
    border-color: {SEMANTIC_DANGER};
    color: #FFFFFF;
}}

QPushButton[variant="danger"]:pressed:enabled {{
    background-color: {SEMANTIC_DANGER};
    border-color: {SEMANTIC_DANGER};
    color: #FFFFFF;
}}

QPushButton[variant="danger"]:disabled {{
    background-color: {BG_SURFACE};
    border-color: {BORDER_SUBTLE};
    color: {TEXT_MUTED};
}}

QPushButton[variant="ghost"], QToolButton[variant="ghost"],
QPushButton[variant="subtle"], QToolButton[variant="subtle"] {{
    background-color: transparent;
    border: none;
    border-radius: {RADIUS_SM}px;
    color: {TEXT_SECONDARY};
    padding: 3px 6px;
}}

QPushButton[variant="ghost"]:hover:enabled, QToolButton[variant="ghost"]:hover:enabled,
QPushButton[variant="subtle"]:hover:enabled, QToolButton[variant="subtle"]:hover:enabled {{
    background-color: {BG_HOVER};
    border: none;
    color: {TEXT_PRIMARY};
}}

QPushButton[variant="ghost"]:pressed:enabled, QToolButton[variant="ghost"]:pressed:enabled,
QPushButton[variant="subtle"]:pressed:enabled, QToolButton[variant="subtle"]:pressed:enabled {{
    background-color: {BG_ACTIVE};
    border: none;
    color: {TEXT_PRIMARY};
}}

QPushButton[variant="ghost"]:checked, QToolButton[variant="ghost"]:checked,
QPushButton[variant="subtle"]:checked, QToolButton[variant="subtle"]:checked {{
    background-color: {ACCENT_SUBTLE};
    border: none;
    color: #FFFFFF;
}}

QPushButton[variant="ghost"]:disabled, QToolButton[variant="ghost"]:disabled,
QPushButton[variant="subtle"]:disabled, QToolButton[variant="subtle"]:disabled {{
    background-color: transparent;
    border: none;
    color: {TEXT_MUTED};
}}

QPushButton[stale="true"] {{
    border: 1px solid {SEMANTIC_WARNING_BORDER};
    background-color: {SEMANTIC_WARNING_BG};
    color: {TEXT_WARNING};
    font-weight: 600;
}}

QPushButton[stale="true"]:hover:enabled {{
    border-color: {SEMANTIC_WARNING};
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
    padding: 3px 22px 3px 8px;
}}

QComboBox:hover:enabled {{
    border-color: {BORDER_STRONG};
}}

QComboBox:disabled {{
    background-color: {BG_SURFACE};
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    border: none;
    width: 20px;
}}

QComboBox::down-arrow {{
    {down_url}
    width: 12px;
    height: 12px;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    border: none;
    background: transparent;
}}

QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    border: none;
    background: transparent;
}}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    {up_url}
    width: 10px;
    height: 10px;
}}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    {down_url}
    width: 10px;
    height: 10px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    selection-background-color: {ACCENT_SUBTLE};
    selection-color: #FFFFFF;
    outline: 0;
}}

/* Checkboxes: visible 16x16 border + crisp white SVG checkmark */
QCheckBox {{
    spacing: 8px;
    color: {TEXT_PRIMARY};
}}

QCheckBox:disabled {{
    color: {TEXT_MUTED};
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
    {check_url}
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

/* Tables & Headers */
QTableWidget, QTableView {{
    background-color: {BG_CANVAS};
    alternate-background-color: {BG_APP};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: {RADIUS_MD}px;
    gridline-color: transparent;
    selection-background-color: {ACCENT_SUBTLE};
    selection-color: #FFFFFF;
    outline: 0;
}}

QTableWidget::item, QTableView::item {{
    padding: 6px 10px;
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
}}

QTableWidget::item:hover, QTableView::item:hover {{
    background-color: {BG_HOVER};
}}

QTableWidget::item:selected, QTableView::item:selected {{
    background-color: {ACCENT_SUBTLE};
    color: #FFFFFF;
}}

QHeaderView::section {{
    background-color: {BG_SURFACE};
    color: {TEXT_SECONDARY};
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding: 6px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QTableCornerButton::section {{
    background-color: {BG_SURFACE};
    border: none;
    border-bottom: 1px solid {BORDER_SUBTLE};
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
    border: 1px solid {BORDER_DEFAULT};
    border-radius: 3px;
    padding: 4px 8px;
    margin: 0px;
    min-width: 0px;
    min-height: 0px;
    font-family: {FONT_UI};
    font-size: 11px;
    font-weight: 400;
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
    color: {TEXT_WARNING};
    border: 1px solid {SEMANTIC_WARNING_BORDER};
    border-left: 3px solid {SEMANTIC_WARNING};
    border-radius: {RADIUS_SM}px;
    padding: 5px 10px;
}}

QLabel[callout="danger"] {{
    background-color: {SEMANTIC_DANGER_BG};
    color: {TEXT_DANGER};
    border: 1px solid {SEMANTIC_DANGER_BORDER};
    border-left: 3px solid {SEMANTIC_DANGER};
    border-radius: {RADIUS_SM}px;
    padding: 5px 10px;
}}

QLabel[callout="success"] {{
    background-color: {SEMANTIC_SUCCESS_BG};
    color: {TEXT_SUCCESS};
    border: 1px solid {SEMANTIC_SUCCESS_BORDER};
    border-left: 3px solid {SEMANTIC_SUCCESS};
    border-radius: {RADIUS_SM}px;
    padding: 5px 10px;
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


def apply_theme(app: QApplication) -> None:
    """Apply the neutral achromatic studio theme and global stylesheet."""
    app.setStyle("Fusion")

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
