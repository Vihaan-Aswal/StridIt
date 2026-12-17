"""First-run storage & AI models setup dialog (v1.0.0).

Shown once on first interactive launch when ``config.first_run_completed`` is
False. Strictly suppressed under ``QT_QPA_PLATFORM=offscreen`` or ``pytest`` so
automated test suites never block on a modal dialog.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import DialogFooter, StyledDialog
from stridit.app.ui.icons import build_app_icon
from stridit.app.ui.primitives import SectionDivider, make_mono_font
from stridit.app.ui.tokens import TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY
from stridit.core.config import AppConfig
from stridit.core.identity import APP_NAME
from stridit.core.paths import resolve_storage_preferences


def should_show_first_run(config: AppConfig) -> bool:
    """Return True only on first interactive (non-offscreen, non-pytest) launch."""
    if config.first_run_completed:
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return False
    return not os.environ.get("PYTEST_CURRENT_TEST")


def _format_free_space(raw_path: str, fallback: Path) -> str:
    target = Path(raw_path.strip()).expanduser() if raw_path.strip() else fallback
    probe = target if target.exists() else target.parent
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free_gb = shutil.disk_usage(probe).free / (1024**3)
        return f"{free_gb:.1f} GB free"
    except OSError:
        return "free space unavailable"


class FirstRunDialog(StyledDialog):
    """First-run wizard for confirming storage folders and downloading AI models."""

    def __init__(
        self,
        *,
        config: AppConfig,
        on_download_models: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = config
        self._on_download_models = on_download_models
        self._prefs = resolve_storage_preferences(
            configured_models_dir=config.models_dir,
            configured_export_dir=config.default_export_dir,
        )

        self.setWindowTitle(f"Welcome to {APP_NAME}")
        self.resize(660, 360)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(12)
        icon_lbl = QLabel(self)
        icon_lbl.setPixmap(build_app_icon().pixmap(44, 44))
        hdr_row.addWidget(icon_lbl)

        title_col = QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(3)
        title_lbl = QLabel(f"Welcome to {APP_NAME}", self)
        title_lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 16px; font-weight: 600;")
        title_col.addWidget(title_lbl)

        intro = QLabel(
            f"Choose where {APP_NAME} stores temporary sessions, AI models, and "
            "default exports. You can change these anytime in File → Settings.",
            self,
        )
        intro.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        intro.setWordWrap(True)
        title_col.addWidget(intro)
        hdr_row.addLayout(title_col, stretch=1)
        root.addLayout(hdr_row)

        root.addWidget(SectionDivider("Storage Locations", top_hairline=True, parent=self))

        mono = make_mono_font(8)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)

        # Data Dir
        data_row = QHBoxLayout()
        self.data_dir_edit = QLineEdit(str(self._prefs.data_dir), self)
        self.data_dir_edit.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn = QPushButton("Browse…", self)
        self.browse_data_btn.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn.clicked.connect(
            lambda: self._browse(self.data_dir_edit, "Select App Data Folder")
        )
        self.data_space_label = QLabel("", self)
        self.data_space_label.setFont(mono)
        self.data_space_label.setStyleSheet(f"color: {TEXT_MUTED};")
        data_row.addWidget(self.data_dir_edit, stretch=1)
        data_row.addWidget(self.browse_data_btn)
        data_row.addWidget(self.data_space_label)
        form.addRow("App Data & Sessions:", data_row)

        # Models Dir
        models_row = QHBoxLayout()
        self.models_dir_edit = QLineEdit(config.models_dir or str(self._prefs.models_dir), self)
        self.browse_models_btn = QPushButton("Browse…", self)
        self.browse_models_btn.clicked.connect(
            lambda: self._browse(self.models_dir_edit, "Select AI Models Folder")
        )
        self.models_space_label = QLabel("", self)
        self.models_space_label.setFont(mono)
        self.models_space_label.setStyleSheet(f"color: {TEXT_MUTED};")
        models_row.addWidget(self.models_dir_edit, stretch=1)
        models_row.addWidget(self.browse_models_btn)
        models_row.addWidget(self.models_space_label)
        form.addRow("AI Models Folder:", models_row)

        # Default Export Dir
        export_row = QHBoxLayout()
        self.export_dir_edit = QLineEdit(
            config.default_export_dir or str(self._prefs.default_export_dir), self
        )
        self.browse_export_btn = QPushButton("Browse…", self)
        self.browse_export_btn.clicked.connect(
            lambda: self._browse(self.export_dir_edit, "Select Default Export Folder")
        )
        self.export_space_label = QLabel("", self)
        self.export_space_label.setFont(mono)
        self.export_space_label.setStyleSheet(f"color: {TEXT_MUTED};")
        export_row.addWidget(self.export_dir_edit, stretch=1)
        export_row.addWidget(self.browse_export_btn)
        export_row.addWidget(self.export_space_label)
        form.addRow("Default Export Folder:", export_row)

        root.addLayout(form)
        root.addStretch(1)

        self.use_defaults_btn = QPushButton("Use Defaults", self)
        self.use_defaults_btn.setProperty("variant", "ghost")
        self.use_defaults_btn.clicked.connect(self._on_use_defaults)
        self.download_models_btn = QPushButton("Download AI Models…", self)
        self.download_models_btn.setEnabled(on_download_models is not None)
        self.download_models_btn.clicked.connect(self._on_download_clicked)

        self.footer = DialogFooter(
            confirm_text="Get Started",
            cancel_text=None,
            primary=True,
            left_widgets=[self.use_defaults_btn, self.download_models_btn],
            parent=self,
        )
        self.continue_btn = self.footer.confirm_btn
        self.footer.confirmed.connect(self.accept)
        root.addWidget(self.footer)

        self.data_dir_edit.textChanged.connect(self._refresh_space_labels)
        self.models_dir_edit.textChanged.connect(self._refresh_space_labels)
        self.export_dir_edit.textChanged.connect(self._refresh_space_labels)
        self._refresh_space_labels()

    def _browse(self, target: QLineEdit, title: str) -> None:
        start_dir = target.text().strip() or str(self._prefs.data_dir)
        chosen = QFileDialog.getExistingDirectory(self, title, start_dir)
        if chosen:
            target.setText(chosen)

    def _refresh_space_labels(self) -> None:
        self.data_space_label.setText(
            _format_free_space(self.data_dir_edit.text(), self._prefs.data_dir)
        )
        self.models_space_label.setText(
            _format_free_space(self.models_dir_edit.text(), self._prefs.models_dir)
        )
        self.export_space_label.setText(
            _format_free_space(self.export_dir_edit.text(), self._prefs.default_export_dir)
        )

    def _on_use_defaults(self) -> None:
        if self._prefs.tier == "installed":
            self.data_dir_edit.setText(str(self._prefs.data_dir))
        self.models_dir_edit.setText(str(self._prefs.models_dir))
        self.export_dir_edit.setText(str(self._prefs.default_export_dir))

    def _on_download_clicked(self) -> None:
        if self._on_download_models is not None:
            self._on_download_models()

    def result_data_dir(self) -> str | None:
        """Return customized data dir when in installed tier, else ``None``."""
        if self._prefs.tier != "installed":
            return None
        val = self.data_dir_edit.text().strip()
        return val if val else None

    def result_config(self) -> AppConfig:
        """Return updated ``AppConfig`` with ``first_run_completed=True``."""
        raw_models = self.models_dir_edit.text().strip()
        raw_export = self.export_dir_edit.text().strip()
        return replace(
            self._base_config,
            models_dir=raw_models if raw_models else None,
            default_export_dir=raw_export if raw_export else None,
            first_run_completed=True,
        )
