"""Compact marker export format/kind picker (P12).

The dialog only chooses format and marker kinds; ``MainWindow`` owns the
save-file prompt and the atomic write, keeping this widget side-effect free.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import DialogFooter, DialogHeader, StyledDialog
from stridit.app.ui.primitives import (
    SectionDivider,
    StatusPill,
    install_wheel_guard,
    make_mono_font,
)
from stridit.app.ui.tokens import TEXT_SECONDARY
from stridit.pipeline.markers import MarkerKind, TimelineMarker, filter_markers

MarkerExportFormat = Literal["edl", "xml"]


class _FooterButtonBoxShim:
    """Compatibility shim exposing ``.button(StandardButton.Ok)`` for existing tests."""

    def __init__(self, footer: DialogFooter) -> None:
        self._footer = footer

    def button(self, which: QDialogButtonBox.StandardButton) -> QPushButton | None:
        if which == QDialogButtonBox.StandardButton.Ok:
            return self._footer.confirm_btn
        if which == QDialogButtonBox.StandardButton.Cancel:
            return self._footer.cancel_btn
        return None


class MarkerExportDialog(StyledDialog):
    """Choose EDL/XML format and marker kinds with a live selection count."""

    def __init__(
        self,
        markers: Sequence[TimelineMarker],
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Markers")
        self.setMinimumWidth(420)
        self._markers: list[TimelineMarker] = list(markers)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        layout.addWidget(
            DialogHeader(
                "Export Timeline Markers",
                subtitle=(
                    "Export scene cuts, flicker flags, and locked keyframes for DaVinci Resolve."
                ),
                icon_name="flag",
                parent=self,
            )
        )

        layout.addWidget(SectionDivider("Format", top_hairline=False, parent=self))
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(6)

        self.format_combo = QComboBox(self)
        self.format_combo.addItem("CMX 3600 EDL (.edl)", "edl")
        self.format_combo.addItem("Resolve/FCP XML (.xml)", "xml")
        install_wheel_guard(self.format_combo)
        form.addRow("Format:", self.format_combo)
        layout.addLayout(form)

        layout.addWidget(SectionDivider("Marker Types", top_hairline=True, parent=self))

        n_cuts = sum(1 for m in self._markers if m.kind == "scene_cut")
        n_flicker = sum(1 for m in self._markers if m.kind == "flicker")
        n_locked = sum(1 for m in self._markers if m.kind == "locked")

        mono = make_mono_font(8)

        def _marker_row(
            label: str, count: int, active_variant: str
        ) -> tuple[QCheckBox, StatusPill]:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)
            chk = QCheckBox(label, self)
            chk.setChecked(True)
            pill = StatusPill(
                str(count),
                variant=active_variant if count > 0 else "neutral",
                parent=self,
            )
            pill.setFont(mono)
            row.addWidget(chk)
            row.addStretch(1)
            row.addWidget(pill)
            layout.addLayout(row)
            return chk, pill

        self.scene_cuts_check, self.scene_cuts_pill = _marker_row("Scene Cuts", n_cuts, "accent")
        self.flicker_check, self.flicker_pill = _marker_row("Flagged Flicker", n_flicker, "warning")
        self.locked_check, self.locked_pill = _marker_row("Locked Keyframes", n_locked, "accent")

        self.empty_notice = QLabel(
            "Add locked keyframes or flag frames on the timeline to export markers.",
            self,
        )
        self.empty_notice.setProperty("callout", "warning")
        self.empty_notice.setWordWrap(True)
        self.empty_notice.setVisible(len(self._markers) == 0)
        layout.addWidget(self.empty_notice)

        self.count_label = QLabel("", self)
        self.count_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        layout.addWidget(self.count_label)

        self.footer = DialogFooter(
            confirm_text="Export Markers…",
            cancel_text="Cancel",
            primary=True,
            parent=self,
        )
        self.footer.confirmed.connect(self._on_accept)
        self.footer.cancelled.connect(self.reject)
        self._buttons = _FooterButtonBoxShim(self.footer)
        layout.addWidget(self.footer)

        for check in (self.scene_cuts_check, self.flicker_check, self.locked_check):
            check.toggled.connect(self._refresh_count)
        self._refresh_count()
        self.setTabOrder(self.format_combo, self.scene_cuts_check)
        self.setTabOrder(self.scene_cuts_check, self.flicker_check)
        self.setTabOrder(self.flicker_check, self.locked_check)
        self.setTabOrder(self.locked_check, self.footer.confirm_btn)
        if self.footer.cancel_btn is not None:
            self.setTabOrder(self.footer.confirm_btn, self.footer.cancel_btn)

    def selected_format(self) -> MarkerExportFormat:
        """Return ``"edl"`` or ``"xml"`` for the current combo selection."""
        data = self.format_combo.currentData()
        return "xml" if data == "xml" else "edl"

    def selected_kinds(self) -> tuple[MarkerKind, ...]:
        """Return the enabled marker kinds in canonical order."""
        kinds: list[MarkerKind] = []
        if self.scene_cuts_check.isChecked():
            kinds.append("scene_cut")
        if self.flicker_check.isChecked():
            kinds.append("flicker")
        if self.locked_check.isChecked():
            kinds.append("locked")
        return tuple(kinds)

    def selected_markers(self) -> list[TimelineMarker]:
        """Return markers matching the currently checked kinds."""
        return filter_markers(
            self._markers,
            scene_cuts=self.scene_cuts_check.isChecked(),
            flicker=self.flicker_check.isChecked(),
            locked=self.locked_check.isChecked(),
        )

    def marker_count(self) -> int:
        """Return the number of currently selected markers."""
        return len(self.selected_markers())

    def _refresh_count(self, *_args: object) -> None:
        count = self.marker_count()
        if len(self._markers) == 0:
            self.count_label.setText("No markers available")
        elif count == 1:
            self.count_label.setText("1 marker selected")
        else:
            self.count_label.setText(f"{count} markers selected")
        self.footer.confirm_btn.setEnabled(count > 0)

    def _on_accept(self) -> None:
        if self.marker_count() <= 0:
            return
        self.accept()
