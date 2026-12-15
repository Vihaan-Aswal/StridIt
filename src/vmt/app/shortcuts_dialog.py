"""Keyboard shortcuts cheat sheet dialog with live search (M4-07, FR-Y09)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.app.ui.primitives import make_mono_font
from vmt.app.ui.shortcuts import SHORTCUT_SPECS

# Backward-compatible tuple export for existing tests
SHORTCUT_ENTRIES: tuple[tuple[str, str, str], ...] = tuple(
    (spec.category, spec.key, spec.description) for spec in SHORTCUT_SPECS
)


class ShortcutsDialog(StyledDialog):
    """Modal cheat sheet auto-populated from ``SHORTCUT_SPECS`` with live search."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, title="Keyboard Shortcuts")
        self.resize(620, 500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter shortcuts by key, action, or category…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search_edit)

        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(["Category", "Shortcut", "Action"])
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, stretch=1)

        close_btn = QPushButton("Close", self)
        close_btn.setProperty("variant", "primary")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)

        self._populate_rows(SHORTCUT_ENTRIES)

    def _populate_rows(
        self, entries: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]]
    ) -> None:
        self.table.setRowCount(len(entries))
        mono = make_mono_font(9)
        for row, (cat, key, desc) in enumerate(entries):
            self.table.setItem(row, 0, QTableWidgetItem(cat))
            key_item = QTableWidgetItem(key)
            key_item.setFont(mono)
            key_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(row, 1, key_item)
            self.table.setItem(row, 2, QTableWidgetItem(desc))

    def _apply_filter(self, text: str) -> None:
        q = text.strip().lower()
        if not q:
            self._populate_rows(SHORTCUT_ENTRIES)
            return
        filtered = [
            entry
            for entry in SHORTCUT_ENTRIES
            if q in entry[0].lower() or q in entry[1].lower() or q in entry[2].lower()
        ]
        self._populate_rows(filtered)
