"""Settings dialog for storage, processing, and hardware status (M6A-01, v1.0.0)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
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
from stridit.app.ui.tokens import TEXT_MUTED, TEXT_SECONDARY
from stridit.core.config import AppConfig
from stridit.core.hardware import HardwareReport
from stridit.core.identity import APP_NAME
from stridit.core.paths import resolve_storage_preferences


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
            configured_export_dir=config.default_export_dir,
        )

        self.setWindowTitle(f"{APP_NAME} Settings")
        self.resize(680, 540)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 20, 16)
        root.setSpacing(10)

        root.addWidget(
            DialogHeader(
                "Settings",
                subtitle=(
                    "Configure storage folders, matting defaults, and inspect hardware status."
                ),
                icon_name="sliders",
                parent=self,
            )
        )

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 4, 0)
        body.setSpacing(10)

        mono = make_mono_font(8)

        # 1. Storage Paths (flat hairline section)
        body.addWidget(SectionDivider("Storage Paths", top_hairline=False, parent=content))
        storage_form = QFormLayout()
        storage_form.setContentsMargins(0, 0, 0, 0)
        storage_form.setSpacing(6)

        data_row = QHBoxLayout()
        self.data_dir_edit = QLineEdit(str(data_root), content)
        self.data_dir_edit.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn = QPushButton("Browse…", content)
        self.browse_data_btn.setEnabled(self._prefs.tier == "installed")
        self.browse_data_btn.clicked.connect(self._on_browse_data)
        self.data_space_label = QLabel("", content)
        self.data_space_label.setFont(mono)
        self.data_space_label.setStyleSheet(f"color: {TEXT_MUTED};")
        data_row.addWidget(self.data_dir_edit, stretch=1)
        data_row.addWidget(self.browse_data_btn)
        data_row.addWidget(self.data_space_label)
        storage_form.addRow("App Data & Sessions:", data_row)

        if self._prefs.tier == "installed":
            note_text = "Changes take effect after restarting."
        elif self._prefs.tier == "portable":
            note_text = "Managed by portable mode."
        else:
            note_text = "Managed by environment variable."
        self.data_root_label = QLabel(
            f"{data_root} ({_format_free_space(data_root)}) — {note_text}",
            content,
        )
        self.data_root_label.setWordWrap(True)
        self.data_root_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        storage_form.addRow("", self.data_root_label)

        export_row = QHBoxLayout()
        self.export_dir_edit = QLineEdit(config.default_export_dir or "", content)
        self.export_dir_edit.setPlaceholderText(str(self._prefs.default_export_dir))
        self.browse_export_btn = QPushButton("Browse…", content)
        self.browse_export_btn.clicked.connect(self._on_browse_export)
        self.reset_export_btn = QPushButton("Default", content)
        self.reset_export_btn.setProperty("variant", "ghost")
        self.reset_export_btn.clicked.connect(lambda: self.export_dir_edit.clear())
        self.export_space_label = QLabel("", content)
        self.export_space_label.setFont(mono)
        self.export_space_label.setStyleSheet(f"color: {TEXT_MUTED};")
        export_row.addWidget(self.export_dir_edit, stretch=1)
        export_row.addWidget(self.browse_export_btn)
        export_row.addWidget(self.reset_export_btn)
        export_row.addWidget(self.export_space_label)
        storage_form.addRow("Default Export Folder:", export_row)

        clean_row = QHBoxLayout()
        self.clean_sessions_btn = QPushButton("Clean Temp Sessions Now", content)
        self.clean_sessions_btn.setEnabled(on_clean_sessions is not None)
        self.clean_sessions_btn.setToolTip(
            "Delete abandoned temporary session caches to reclaim disk space."
        )
        self.clean_sessions_btn.clicked.connect(self._on_clean_clicked)
        self.open_data_btn = QPushButton("Open Data Folder", content)
        self.open_data_btn.setProperty("variant", "ghost")
        self.open_data_btn.setToolTip("Open the App Data folder in Windows Explorer.")
        self.open_data_btn.clicked.connect(self._on_open_data_folder)
        self.clean_status_label = QLabel("", content)
        self.clean_status_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        clean_row.addWidget(self.clean_sessions_btn)
        clean_row.addWidget(self.open_data_btn)
        clean_row.addWidget(self.clean_status_label, stretch=1)
        storage_form.addRow("Workspace:", clean_row)

        self.storage_usage_label = QLabel("", content)
        self.storage_usage_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        storage_form.addRow("Disk Usage:", self.storage_usage_label)
        body.addLayout(storage_form)

        # 2. Processing
        body.addWidget(SectionDivider("Processing", top_hairline=True, parent=content))
        proc_form = QFormLayout()
        proc_form.setContentsMargins(0, 0, 0, 0)
        proc_form.setSpacing(6)

        self.detail_combo = QComboBox(content)
        self.detail_combo.addItem("Fast (720p)", 0.42)
        self.detail_combo.addItem("Balanced (1080p)", 0.94)
        self.detail_combo.addItem("Full Detail (Native)", 2.07)
        if config.matting_budget_mp > 1.0:
            self.detail_combo.setCurrentIndex(2)
        elif config.matting_budget_mp >= 0.8:
            self.detail_combo.setCurrentIndex(1)
        else:
            self.detail_combo.setCurrentIndex(0)
        self.detail_combo.setToolTip(
            "Default resolution for soft-alpha matting: Fast uses less VRAM and time; "
            "Full Detail keeps the finest hair edges."
        )
        proc_form.addRow("Default Matting Quality:", self.detail_combo)

        self.autosave_spin = QSpinBox(content)
        self.autosave_spin.setRange(10, 600)
        self.autosave_spin.setSuffix(" s")
        self.autosave_spin.setValue(config.autosave_interval_s)
        self.autosave_spin.setToolTip(
            f"How often {APP_NAME} saves a crash-recovery backup of your project."
        )
        proc_form.addRow("Autosave Interval:", self.autosave_spin)

        self.refine_edges_check = QCheckBox("Smooth edge transitions", content)
        self.refine_edges_check.setChecked(config.refine_edges)
        self.refine_edges_check.setToolTip(
            "Applies subtle edge smoothing during matting to reduce stair-stepping."
        )
        proc_form.addRow("Edge Filter:", self.refine_edges_check)
        body.addLayout(proc_form)

        # 3. Hardware (read-only)
        body.addWidget(SectionDivider("Hardware", top_hairline=True, parent=content))
        hw_form = QFormLayout()
        hw_form.setContentsMargins(0, 0, 0, 0)
        hw_form.setSpacing(6)
        gpu = hardware.selected_gpu
        if gpu is not None:
            gpu_desc = f"{gpu.name} ({gpu.vram_total_mb} MB total, {gpu.vram_free_mb} MB free)"
        else:
            gpu_desc = "No supported NVIDIA GPU detected"
        hw_form.addRow("GPU:", QLabel(gpu_desc, content))
        hw_form.addRow("NVIDIA Driver:", QLabel(hardware.driver_version or "Unavailable", content))
        status_pill = StatusPill(
            "AI Ready" if hardware.ai_ready else "AI Disabled",
            variant="ready" if hardware.ai_ready else "danger",
            show_dot=True,
            parent=content,
        )
        hw_form.addRow("Status:", status_pill)
        power_text = "AC Power" if hardware.power_source == "ac" else "Battery"
        self.power_value_label = QLabel(power_text, content)
        hw_form.addRow("Power:", self.power_value_label)
        body.addLayout(hw_form)
        body.addStretch(1)

        scroll.setWidget(content)
        root.addWidget(scroll, stretch=1)

        self.footer = DialogFooter(
            confirm_text="Save",
            cancel_text="Cancel",
            primary=True,
            parent=self,
        )
        self.footer.confirmed.connect(self.accept)
        self.footer.cancelled.connect(self.reject)
        root.addWidget(self.footer)

        install_wheel_guard(self.detail_combo, self.autosave_spin)

        self.data_dir_edit.textChanged.connect(self._refresh_space_labels)
        self.export_dir_edit.textChanged.connect(self._refresh_space_labels)
        self._refresh_space_labels()
        self._refresh_usage_label()
        self.setTabOrder(self.data_dir_edit, self.export_dir_edit)
        self.setTabOrder(self.export_dir_edit, self.browse_export_btn)
        self.setTabOrder(self.browse_export_btn, self.clean_sessions_btn)
        self.setTabOrder(self.clean_sessions_btn, self.open_data_btn)
        self.setTabOrder(self.open_data_btn, self.detail_combo)
        self.setTabOrder(self.detail_combo, self.autosave_spin)
        self.setTabOrder(self.autosave_spin, self.refine_edges_check)

    def _on_open_data_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        self._data_root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._data_root)))

    def _refresh_usage_label(self) -> None:
        def _dir_mb(sub: str) -> float:
            p = self._data_root / sub
            if not p.is_dir():
                return 0.0
            total = 0
            try:
                for f in p.rglob("*"):
                    if f.is_file():
                        total += f.stat().st_size
            except OSError:
                pass
            return total / (1024 * 1024)

        sess_mb = _dir_mb("sessions")
        models_mb = _dir_mb("models")
        logs_mb = _dir_mb("logs")
        self.storage_usage_label.setText(
            f"Sessions: {sess_mb:.1f} MB · Models: {models_mb:.1f} MB · Logs: {logs_mb:.1f} MB"
        )

    def _refresh_space_labels(self) -> None:
        d_txt = self.data_dir_edit.text().strip()
        e_txt = self.export_dir_edit.text().strip()
        self.data_space_label.setText(
            _format_free_space(Path(d_txt).expanduser() if d_txt else self._data_root)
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
        raw_export = self.export_dir_edit.text().strip()
        budget_mp = float(self.detail_combo.currentData())
        return replace(
            self._base_config,
            models_dir=None,
            default_export_dir=raw_export if raw_export else None,
            keep_session_for_resume=self._base_config.keep_session_for_resume,
            matting_engine="matanyone_e",
            matting_budget_mp=budget_mp,
            autosave_interval_s=int(self.autosave_spin.value()),
            refine_edges=self.refine_edges_check.isChecked(),
        )
