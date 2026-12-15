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
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.app.ui.icons import make_icon
from vmt.app.ui.tokens import TEXT_SECONDARY
from vmt.core.config import AppConfig
from vmt.core.identity import APP_NAME
from vmt.core.paths import resolve_storage_preferences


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
        self.resize(640, 310)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(10)
        icon_lbl = QLabel(self)
        icon_lbl.setPixmap(make_icon("film", 24, TEXT_SECONDARY).pixmap(24, 24))
        hdr_row.addWidget(icon_lbl)
        title_lbl = QLabel(f"Welcome to {APP_NAME}", self)
        title_lbl.setStyleSheet("font-size: 16px; font-weight: 600;")
        hdr_row.addWidget(title_lbl, stretch=1)
        root.addLayout(hdr_row)

        intro = QLabel(
            f"Choose where {APP_NAME} stores temporary sessions, AI model weights, and "
            "default exports. You can change these folders anytime in File → Settings.",
            self,
        )
        intro.setProperty("role", "muted")
        intro.setWordWrap(True)
        root.addWidget(intro)

        box = QGroupBox("Storage Locations", self)
        form = QFormLayout(box)

        # Data Dir
        data_row = QHBoxLayout()
        self.data_dir_edit = QLineEdit(str(self._prefs.data_dir), box)
        self.data_dir_edit.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn = QPushButton("Browse...", box)
        self.browse_data_btn.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn.clicked.connect(
            lambda: self._browse(self.data_dir_edit, "Select App Data Folder")
        )
        self.data_space_label = QLabel("", box)
        data_row.addWidget(self.data_dir_edit, stretch=1)
        data_row.addWidget(self.browse_data_btn)
        data_row.addWidget(self.data_space_label)
        form.addRow("App Data & Sessions:", data_row)

        # Models Dir
        models_row = QHBoxLayout()
        self.models_dir_edit = QLineEdit(config.models_dir or str(self._prefs.models_dir), box)
        self.browse_models_btn = QPushButton("Browse...", box)
        self.browse_models_btn.clicked.connect(
            lambda: self._browse(self.models_dir_edit, "Select AI Models Folder")
        )
        self.models_space_label = QLabel("", box)
        models_row.addWidget(self.models_dir_edit, stretch=1)
        models_row.addWidget(self.browse_models_btn)
        models_row.addWidget(self.models_space_label)
        form.addRow("AI Models Folder:", models_row)

        # Default Export Dir
        export_row = QHBoxLayout()
        self.export_dir_edit = QLineEdit(
            config.default_export_dir or str(self._prefs.default_export_dir), box
        )
        self.browse_export_btn = QPushButton("Browse...", box)
        self.browse_export_btn.clicked.connect(
            lambda: self._browse(self.export_dir_edit, "Select Default Export Folder")
        )
        self.export_space_label = QLabel("", box)
        export_row.addWidget(self.export_dir_edit, stretch=1)
        export_row.addWidget(self.browse_export_btn)
        export_row.addWidget(self.export_space_label)
        form.addRow("Default Export Folder:", export_row)

        root.addWidget(box)

        btn_row = QHBoxLayout()
        self.use_defaults_btn = QPushButton("Use Defaults", self)
        self.use_defaults_btn.clicked.connect(self._on_use_defaults)
        self.download_models_btn = QPushButton("Download AI Models...", self)
        self.download_models_btn.setEnabled(on_download_models is not None)
        self.download_models_btn.clicked.connect(self._on_download_clicked)
        self.continue_btn = QPushButton("Continue / Skip for Now", self)
        self.continue_btn.setProperty("variant", "primary")
        self.continue_btn.setDefault(True)
        self.continue_btn.clicked.connect(self.accept)

        btn_row.addWidget(self.use_defaults_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.download_models_btn)
        btn_row.addWidget(self.continue_btn)
        root.addLayout(btn_row)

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
