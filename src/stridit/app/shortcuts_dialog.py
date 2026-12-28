"""Keyboard shortcuts cheat sheet dialog with grouped keycaps and live search (M4-07, FR-Y09)."""

from __future__ import annotations

from collections import OrderedDict

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import DialogFooter, DialogHeader, StyledDialog
from stridit.app.ui.primitives import KeycapSequence, SectionDivider
from stridit.app.ui.shortcuts import SHORTCUT_SPECS
from stridit.app.ui.tokens import BG_HOVER, RADIUS_SM, TEXT_PRIMARY, TEXT_SECONDARY

# Backward-compatible tuple export for existing tests
SHORTCUT_ENTRIES: tuple[tuple[str, str, str], ...] = tuple(
    (spec.category, spec.key, spec.description) for spec in SHORTCUT_SPECS
)


class _ShortcutTableCompat:
    """Lightweight compatibility shim exposing ``.rowCount()`` for existing tests."""

    def __init__(self, dlg: ShortcutsDialog) -> None:
        self._dlg = dlg

    def rowCount(self) -> int:
        return self._dlg._visible_count


class ShortcutsDialog(StyledDialog):
    """Modal cheat sheet auto-populated from ``SHORTCUT_SPECS`` with grouped keycap rows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, title="Keyboard Shortcuts")
        self.resize(640, 520)
        self._visible_count: int = 0
        self.table = _ShortcutTableCompat(self)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        layout.addWidget(
            DialogHeader(
                "Keyboard Shortcuts",
                subtitle="Workspace, prompt, playback, and timeline shortcuts.",
                parent=self,
            )
        )

        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter shortcuts by key, action, or category…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._apply_filter)
        layout.addWidget(self.search_edit)

        self.content_stack = QStackedWidget(self)

        # Page 0: Grouped scrollable shortcut list with KeycapSequence chips
        self._scroll = QScrollArea(self.content_stack)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._list_host = QWidget(self._scroll)
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 6, 0)
        self._list_layout.setSpacing(4)
        self._list_layout.addStretch(1)
        self._scroll.setWidget(self._list_host)
        self.content_stack.addWidget(self._scroll)

        # Page 1: Friendly zero-results empty state
        empty_page = QWidget(self.content_stack)
        empty_layout = QVBoxLayout(empty_page)
        empty_layout.setContentsMargins(24, 32, 24, 32)
        empty_layout.setSpacing(8)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.empty_label = QLabel("No matching shortcuts", empty_page)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 13px;")
        empty_layout.addWidget(self.empty_label)

        self.clear_filter_btn = QPushButton("Clear filter", empty_page)
        self.clear_filter_btn.setProperty("variant", "ghost")
        self.clear_filter_btn.clicked.connect(self.search_edit.clear)
        empty_layout.addWidget(self.clear_filter_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        self.content_stack.addWidget(empty_page)

        layout.addWidget(self.content_stack, stretch=1)

        self.footer = DialogFooter(
            confirm_text="Close",
            cancel_text=None,
            primary=False,
            parent=self,
        )
        self.footer.confirmed.connect(self.accept)
        layout.addWidget(self.footer)
        self.setTabOrder(self.search_edit, self._scroll)
        self.setTabOrder(self._scroll, self.footer.confirm_btn)

        self._populate_rows(SHORTCUT_ENTRIES)

    def _populate_rows(
        self,
        entries: tuple[tuple[str, str, str], ...] | list[tuple[str, str, str]],
        *,
        query: str = "",
    ) -> None:
        while self._list_layout.count() > 1:
            item = self._list_layout.takeAt(0)
            if item is None:
                break
            w = item.widget()
            if w is not None:
                w.deleteLater()

        self._visible_count = len(entries)
        if not entries:
            self.empty_label.setText(f"No shortcuts match '{query}'" if query else "No shortcuts")
            self.content_stack.setCurrentIndex(1)
            return

        self.content_stack.setCurrentIndex(0)
        grouped: OrderedDict[str, list[tuple[str, str]]] = OrderedDict()
        for cat, key, desc in entries:
            grouped.setdefault(cat, []).append((key, desc))

        row_style = (
            f"QFrame#shortcutRow {{ background: transparent; border: none; "
            f"border-radius: {RADIUS_SM}px; }}\n"
            f"QFrame#shortcutRow:hover {{ background-color: {BG_HOVER}; }}"
        )

        for cat_idx, (category, items) in enumerate(grouped.items()):
            divider = SectionDivider(category, top_hairline=(cat_idx > 0), parent=self._list_host)
            self._list_layout.insertWidget(self._list_layout.count() - 1, divider)
            for key, desc in items:
                row = QFrame(self._list_host)
                row.setObjectName("shortcutRow")
                row.setStyleSheet(row_style)
                r_layout = QHBoxLayout(row)
                r_layout.setContentsMargins(6, 4, 6, 4)
                r_layout.setSpacing(12)

                desc_lbl = QLabel(desc, row)
                desc_lbl.setStyleSheet(
                    f"color: {TEXT_PRIMARY}; font-size: 12px; "
                    "background: transparent; border: none;"
                )
                r_layout.addWidget(desc_lbl, stretch=1)

                seq = KeycapSequence(key, row)
                r_layout.addWidget(seq)
                self._list_layout.insertWidget(self._list_layout.count() - 1, row)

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
        self._populate_rows(filtered, query=text.strip())
