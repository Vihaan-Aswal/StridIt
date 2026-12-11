"""Settings dialog for storage, processing, and hardware status (M6A-01, docs/07 §6)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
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

from vmt.core.config import AppConfig
from vmt.core.hardware import HardwareReport
from vmt.core.identity import APP_NAME


def _format_free_space(path: Path) -> str:
    probe = path if path.exists() else path.parent
    try:
        free_gb = shutil.disk_usage(probe).free / (1024**3)
        return f"{free_gb:.1f} GB free"
    except OSError:
        return "free space unavailable"


class SettingsDialog(QDialog):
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

        self.setWindowTitle(f"{APP_NAME} Settings")
        self.resize(620, 440)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        # 1. Storage Paths
        storage_box = QGroupBox("Storage Paths", self)
        storage_form = QFormLayout(storage_box)

        self.data_root_label = QLabel(
            f"{data_root} ({_format_free_space(data_root)})",
            storage_box,
        )
        self.data_root_label.setWordWrap(True)
        storage_form.addRow("Active Data Root:", self.data_root_label)

        models_row = QHBoxLayout()
        self.models_dir_edit = QLineEdit(config.models_dir or "", storage_box)
        self.models_dir_edit.setPlaceholderText(str(data_root / "models"))
        self.browse_models_btn = QPushButton("Browse...", storage_box)
        self.browse_models_btn.clicked.connect(self._on_browse_models)
        self.reset_models_btn = QPushButton("Default", storage_box)
        self.reset_models_btn.clicked.connect(lambda: self.models_dir_edit.clear())
        models_row.addWidget(self.models_dir_edit, stretch=1)
        models_row.addWidget(self.browse_models_btn)
        models_row.addWidget(self.reset_models_btn)
        storage_form.addRow("Models Folder:", models_row)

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

        self.engine_combo = QComboBox(proc_box)
        self.engine_combo.addItem("MatAnyone-E (Default, Fast + Ultra 2.07 MP)", "matanyone_e")
        self.engine_combo.addItem("MatAnyone 2 (Fallback, up to 0.94 MP)", "matanyone2")
        self.engine_combo.setCurrentIndex(1 if config.matting_engine == "matanyone2" else 0)
        proc_form.addRow("Matting Engine:", self.engine_combo)

        self.detail_combo = QComboBox(proc_box)
        self.detail_combo.addItem("Standard (0.42 MP)", 0.42)
        self.detail_combo.addItem("High Detail (0.94 MP)", 0.94)
        self.detail_combo.addItem("Ultra / Native (2.07 MP)", 2.07)
        if config.matting_budget_mp > 1.0 and config.matting_engine == "matanyone_e":
            self.detail_combo.setCurrentIndex(2)
        elif config.matting_budget_mp >= 0.8:
            self.detail_combo.setCurrentIndex(1)
        else:
            self.detail_combo.setCurrentIndex(0)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        self._on_engine_changed()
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
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _on_browse_models(self) -> None:
        start_dir = self.models_dir_edit.text().strip() or str(self._data_root)
        chosen = QFileDialog.getExistingDirectory(self, "Select Models Folder", start_dir)
        if chosen:
            self.models_dir_edit.setText(chosen)

    def _on_clean_clicked(self) -> None:
        if self._on_clean_sessions is not None:
            self.clean_status_label.setText(self._on_clean_sessions())

    def _on_engine_changed(self) -> None:
        allow_ultra = str(self.engine_combo.currentData()) == "matanyone_e"
        if not allow_ultra and self.detail_combo.currentIndex() == 2:
            self.detail_combo.setCurrentIndex(1)
        model = self.detail_combo.model()
        item_fn = getattr(model, "item", None)
        if callable(item_fn):
            item = item_fn(2)
            if item is not None:
                item.setEnabled(allow_ultra)

    def result_config(self) -> AppConfig:
        """Return an updated ``AppConfig`` reflecting the dialog inputs."""
        raw_models = self.models_dir_edit.text().strip()
        engine = str(self.engine_combo.currentData())
        budget_mp = float(self.detail_combo.currentData())
        if engine == "matanyone2" and budget_mp > 0.94:
            budget_mp = 0.94
        return replace(
            self._base_config,
            models_dir=raw_models if raw_models else None,
            keep_session_for_resume=self.keep_session_check.isChecked(),
            matting_engine=engine,
            matting_budget_mp=budget_mp,
            autosave_interval_s=int(self.autosave_spin.value()),
            refine_edges=self.refine_edges_check.isChecked(),
        )
