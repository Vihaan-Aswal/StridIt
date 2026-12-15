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
    QLabel,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.app.ui.primitives import install_wheel_guard
from vmt.pipeline.markers import MarkerKind, TimelineMarker, filter_markers

MarkerExportFormat = Literal["edl", "xml"]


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
        self.setMinimumWidth(360)
        self._markers: list[TimelineMarker] = list(markers)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.format_combo = QComboBox(self)
        self.format_combo.addItem("CMX 3600 EDL (.edl)", "edl")
        self.format_combo.addItem("Resolve/FCP XML (.xml)", "xml")
        install_wheel_guard(self.format_combo)
        form.addRow("Format:", self.format_combo)
        layout.addLayout(form)

        n_cuts = sum(1 for m in self._markers if m.kind == "scene_cut")
        n_flicker = sum(1 for m in self._markers if m.kind == "flicker")
        n_locked = sum(1 for m in self._markers if m.kind == "locked")

        self.scene_cuts_check = QCheckBox(f"Scene Cuts ({n_cuts})", self)
        self.scene_cuts_check.setChecked(True)
        layout.addWidget(self.scene_cuts_check)

        self.flicker_check = QCheckBox(f"Flagged Flicker ({n_flicker})", self)
        self.flicker_check.setChecked(True)
        layout.addWidget(self.flicker_check)

        self.locked_check = QCheckBox(f"Locked Keyframes ({n_locked})", self)
        self.locked_check.setChecked(True)
        layout.addWidget(self.locked_check)

        self.count_label = QLabel("", self)
        layout.addWidget(self.count_label)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        ok_btn = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setProperty("variant", "primary")
        self._buttons.accepted.connect(self._on_accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        for check in (self.scene_cuts_check, self.flicker_check, self.locked_check):
            check.toggled.connect(self._refresh_count)
        self._refresh_count()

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
        self.count_label.setText(f"{count} marker(s) selected")
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(count > 0)

    def _on_accept(self) -> None:
        if self.marker_count() <= 0:
            return
        self.accept()
