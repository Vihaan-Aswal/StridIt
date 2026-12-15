"""Settings dialog for storage, processing, and hardware status (M6A-01, v1.0.0)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.app.ui.primitives import install_wheel_guard
from vmt.core.config import AppConfig
from vmt.core.hardware import HardwareReport
from vmt.core.identity import APP_NAME
from vmt.core.paths import resolve_storage_preferences


def _format_free_space(path: Path) -> str:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free_gb = shutil.disk_usage(probe).free / (1024**3)
        return f"{free_gb:.1f} GB free"
    except OSError:
        return "free space unavailable"


class SettingsDialog(StyledDialog):
    """Application settings dialog covering Storage, Processing, and Hardware."""

    def __init__(
        self,
        *,
        config: AppConfig,
        hardware: HardwareReport,
        data_root: Path,
        on_clean_sessions: Callable[[], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._base_config = config
        self._data_root = data_root
        self._on_clean_sessions = on_clean_sessions
        self._prefs = resolve_storage_preferences(
            configured_models_dir=config.models_dir,
            configured_export_dir=config.default_export_dir,
        )

        self.setWindowTitle(f"{APP_NAME} Settings")
        self.resize(660, 500)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # 1. Storage Paths
        storage_box = QGroupBox("Storage Paths", self)
        storage_form = QFormLayout(storage_box)

        data_row = QHBoxLayout()
        self.data_dir_edit = QLineEdit(str(data_root), storage_box)
        self.data_dir_edit.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn = QPushButton("Browse...", storage_box)
        self.browse_data_btn.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn.clicked.connect(self._on_browse_data)
        self.data_space_label = QLabel("", storage_box)
        data_row.addWidget(self.data_dir_edit, stretch=1)
        data_row.addWidget(self.browse_data_btn)
        data_row.addWidget(self.data_space_label)
        storage_form.addRow("App Data & Sessions:", data_row)

        if self._prefs.tier == "installed":
            note_text = "Changes to App Data folder take effect after restarting the app."
        elif self._prefs.tier == "portable":
            note_text = "Controlled by portable.json beside the executable."
        else:
            note_text = "Controlled by environment override."
        self.data_root_label = QLabel(
            f"{data_root} ({_format_free_space(data_root)}) — {note_text}",
            storage_box,
        )
        self.data_root_label.setWordWrap(True)
        self.data_root_label.setStyleSheet("color: #9aa0a6; font-size: 11px;")
        storage_form.addRow("", self.data_root_label)

        models_row = QHBoxLayout()
        self.models_dir_edit = QLineEdit(config.models_dir or "", storage_box)
        self.models_dir_edit.setPlaceholderText(str(data_root / "models"))
        self.browse_models_btn = QPushButton("Browse...", storage_box)
        self.browse_models_btn.clicked.connect(self._on_browse_models)
        self.reset_models_btn = QPushButton("Default", storage_box)
        self.reset_models_btn.clicked.connect(lambda: self.models_dir_edit.clear())
        self.models_space_label = QLabel("", storage_box)
        models_row.addWidget(self.models_dir_edit, stretch=1)
        models_row.addWidget(self.browse_models_btn)
        models_row.addWidget(self.reset_models_btn)
        models_row.addWidget(self.models_space_label)
        storage_form.addRow("AI Models Folder:", models_row)

        export_row = QHBoxLayout()
        self.export_dir_edit = QLineEdit(config.default_export_dir or "", storage_box)
        self.export_dir_edit.setPlaceholderText(str(self._prefs.default_export_dir))
        self.browse_export_btn = QPushButton("Browse...", storage_box)
        self.browse_export_btn.clicked.connect(self._on_browse_export)
        self.reset_export_btn = QPushButton("Default", storage_box)
        self.reset_export_btn.clicked.connect(lambda: self.export_dir_edit.clear())
        self.export_space_label = QLabel("", storage_box)
        export_row.addWidget(self.export_dir_edit, stretch=1)
        export_row.addWidget(self.browse_export_btn)
        export_row.addWidget(self.reset_export_btn)
        export_row.addWidget(self.export_space_label)
        storage_form.addRow("Default Export Folder:", export_row)

        self.keep_session_check = QCheckBox("Keep session data for resume on close", storage_box)
        self.keep_session_check.setChecked(config.keep_session_for_resume)
        storage_form.addRow("", self.keep_session_check)

        clean_row = QHBoxLayout()
        self.clean_sessions_btn = QPushButton("Clean Temp Sessions Now", storage_box)
        self.clean_sessions_btn.setEnabled(on_clean_sessions is not None)
        self.clean_sessions_btn.clicked.connect(self._on_clean_clicked)
        self.clean_status_label = QLabel("", storage_box)
        clean_row.addWidget(self.clean_sessions_btn)
        clean_row.addWidget(self.clean_status_label, stretch=1)
        storage_form.addRow("Workspace:", clean_row)
        root.addWidget(storage_box)

        # 2. Processing
        proc_box = QGroupBox("Processing", self)
        proc_form = QFormLayout(proc_box)

        self.detail_combo = QComboBox(proc_box)
        self.detail_combo.addItem("Standard (0.42 MP)", 0.42)
        self.detail_combo.addItem("High Detail (0.94 MP)", 0.94)
        self.detail_combo.addItem("Ultra / Native (2.07 MP)", 2.07)
        if config.matting_budget_mp > 1.0:
            self.detail_combo.setCurrentIndex(2)
        elif config.matting_budget_mp >= 0.8:
            self.detail_combo.setCurrentIndex(1)
        else:
            self.detail_combo.setCurrentIndex(0)
        proc_form.addRow("Default Matting Quality:", self.detail_combo)

        self.autosave_spin = QSpinBox(proc_box)
        self.autosave_spin.setRange(10, 600)
        self.autosave_spin.setSuffix(" s")
        self.autosave_spin.setValue(config.autosave_interval_s)
        proc_form.addRow("Autosave Interval:", self.autosave_spin)

        self.refine_edges_check = QCheckBox("Enable optional guided edge filter", proc_box)
        self.refine_edges_check.setChecked(config.refine_edges)
        proc_form.addRow("Edge Filter:", self.refine_edges_check)
        root.addWidget(proc_box)

        # 3. Hardware (read-only)
        hw_box = QGroupBox("Hardware Status", self)
        hw_form = QFormLayout(hw_box)
        gpu = hardware.selected_gpu
        if gpu is not None:
            gpu_desc = f"{gpu.name} ({gpu.vram_total_mb} MB total, {gpu.vram_free_mb} MB free)"
        else:
            gpu_desc = "No supported NVIDIA GPU detected"
        hw_form.addRow("GPU:", QLabel(gpu_desc, hw_box))
        hw_form.addRow("NVIDIA Driver:", QLabel(hardware.driver_version or "Unavailable", hw_box))
        status_text = "Supported (AI Ready)" if hardware.ai_ready else "Not Supported (AI Disabled)"
        hw_form.addRow("Status:", QLabel(status_text, hw_box))
        hw_form.addRow("Power Source:", QLabel(hardware.power_source.upper(), hw_box))
        root.addWidget(hw_box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setProperty("variant", "primary")
        install_wheel_guard(self.detail_combo, self.autosave_spin)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.data_dir_edit.textChanged.connect(self._refresh_space_labels)
        self.models_dir_edit.textChanged.connect(self._refresh_space_labels)
        self.export_dir_edit.textChanged.connect(self._refresh_space_labels)
        self._refresh_space_labels()

    def _refresh_space_labels(self) -> None:
        d_txt = self.data_dir_edit.text().strip()
        m_txt = self.models_dir_edit.text().strip()
        e_txt = self.export_dir_edit.text().strip()
        self.data_space_label.setText(
            _format_free_space(Path(d_txt).expanduser() if d_txt else self._data_root)
        )
        self.models_space_label.setText(
            _format_free_space(Path(m_txt).expanduser() if m_txt else (self._data_root / "models"))
        )
        self.export_space_label.setText(
            _format_free_space(
                Path(e_txt).expanduser() if e_txt else self._prefs.default_export_dir
            )
        )

    def _on_browse_data(self) -> None:
        start_dir = self.data_dir_edit.text().strip() or str(self._data_root)
        chosen = QFileDialog.getExistingDirectory(self, "Select App Data Folder", start_dir)
        if chosen:
            self.data_dir_edit.setText(chosen)

    def _on_browse_models(self) -> None:
        start_dir = self.models_dir_edit.text().strip() or str(self._data_root)
        chosen = QFileDialog.getExistingDirectory(self, "Select AI Models Folder", start_dir)
        if chosen:
            self.models_dir_edit.setText(chosen)

    def _on_browse_export(self) -> None:
        start_dir = self.export_dir_edit.text().strip() or str(self._prefs.default_export_dir)
        chosen = QFileDialog.getExistingDirectory(self, "Select Default Export Folder", start_dir)
        if chosen:
            self.export_dir_edit.setText(chosen)

    def _on_clean_clicked(self) -> None:
        if self._on_clean_sessions is not None:
            self.clean_status_label.setText(self._on_clean_sessions())

    def result_data_dir(self) -> str | None:
        """Return updated data dir when editable (installed tier), else ``None``."""
        if self._prefs.tier != "installed":
            return None
        val = self.data_dir_edit.text().strip()
        return val if val else None

    def result_config(self) -> AppConfig:
        """Return an updated ``AppConfig`` reflecting the dialog inputs."""
        raw_models = self.models_dir_edit.text().strip()
        raw_export = self.export_dir_edit.text().strip()
        budget_mp = float(self.detail_combo.currentData())
        return replace(
            self._base_config,
            models_dir=raw_models if raw_models else None,
            default_export_dir=raw_export if raw_export else None,
            keep_session_for_resume=self.keep_session_check.isChecked(),
            matting_engine="matanyone_e",
            matting_budget_mp=budget_mp,
            autosave_interval_s=int(self.autosave_spin.value()),
            refine_edges=self.refine_edges_check.isChecked(),
        )
