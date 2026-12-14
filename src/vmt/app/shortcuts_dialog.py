"""Keyboard shortcuts cheat sheet dialog (M4-07, docs/07 §4)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vmt.core.identity import PROJECT_FILE_EXTENSION

SHORTCUT_ENTRIES: tuple[tuple[str, str, str], ...] = (
    ("Playback", "Space / K", "Play / Pause"),
    ("Playback", "J / L", "Step backward / forward 1 frame"),
    ("Playback", "Left / Right (, / .)", "Step backward / forward 1 frame"),
    ("Playback", "Shift+Left / Shift+Right", "Step 10 frames"),
    ("Playback", "Home / End", "Jump to first / last frame"),
    ("Audio", "Ctrl+M", "Mute / unmute audio"),
    ("Range", "I / O", "Set In / Out point"),
    ("Viewer", "Z", "Zoom to fit"),
    ("Viewer", "1", "Zoom 100%"),
    ("Viewer", "Ctrl+= / Ctrl+-", "Zoom in / out"),
    ("Viewer", "M", "Cycle display mode"),
    ("Tools", "B / E / R", "Brush / Eraser / Box tool"),
    ("Tools", "[ / ]", "Decrease / Increase brush size"),
    ("Tools", "Shift+[ / Shift+]", "Decrease / Increase brush hardness"),
    ("Tracking", "T / Shift+T / Shift+R", "Track / Track Backward / Lock & Re-Track Span"),
    ("Tracking", "Ctrl+Right / Ctrl+Left", "Jump to next / previous flagged flicker frame"),
    ("Tracking", "Esc", "Cancel active job"),
    ("Edit", "Ctrl+Z", "Undo mask or prompt edit"),
    ("Edit", "Ctrl+Y / Ctrl+Shift+Z", "Redo mask or prompt edit"),
    ("File", "Ctrl+O", f"Open video or {PROJECT_FILE_EXTENSION} project"),
    ("File", "Ctrl+S / Ctrl+Shift+S", f"Save / Save As {PROJECT_FILE_EXTENSION} project"),
    ("File", "Ctrl+E", "Export matte or video"),
    ("File", "Ctrl+W", "Close clip"),
    ("Help", "? / F1", "Open Keyboard Shortcuts cheat sheet"),
)


class ShortcutsDialog(QDialog):
    """Modal cheat sheet listing all wired keyboard shortcuts."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        self.resize(560, 480)

        layout = QVBoxLayout(self)
        self.table = QTableWidget(len(SHORTCUT_ENTRIES), 3, self)
        self.table.setHorizontalHeaderLabels(["Category", "Shortcut", "Action"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)

        for row, (cat, key, desc) in enumerate(SHORTCUT_ENTRIES):
            self.table.setItem(row, 0, QTableWidgetItem(cat))
            key_item = QTableWidgetItem(key)
            key_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 1, key_item)
            self.table.setItem(row, 2, QTableWidgetItem(desc))

        layout.addWidget(self.table, stretch=1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)
