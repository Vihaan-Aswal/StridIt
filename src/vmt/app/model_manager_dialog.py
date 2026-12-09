"""Offline Model Weights manager dialog (M6A-02, FR-Y01, P-07)."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vmt.core.config import AppConfig
from vmt.core.identity import APP_NAME
from vmt.core.models import ModelStatus, inspect_all_models

_STATE_LABELS = {
    "verified": ("Verified (SHA-256 OK)", "#6cd97e"),
    "missing": ("Missing", "#f0b860"),
    "corrupt": ("Corrupt (SHA-256 mismatch)", "#f07070"),
}


class ModelManagerDialog(QDialog):
    """Strictly offline model weight inspector and folder locator."""

    def __init__(
        self,
        *,
        config: AppConfig,
        on_models_dir_changed: Callable[[str], None] | None = None,
        verify_on_open: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._on_models_dir_changed = on_models_dir_changed
        self.statuses: list[ModelStatus] = []

        self.setWindowTitle(f"{APP_NAME} Model Weights (Offline)")
        self.resize(680, 380)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "AI weights are verified strictly offline via SHA-256 (no automatic downloads). "
            "Place edgetam.pt and MatAnyone 2 model.safetensors + config.json in your models "
            "folder, or click Locate Models Folder.",
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._rows_container = QGroupBox("Registered Models", self)
        self._rows_layout = QFormLayout(self._rows_container)
        self._model_labels: dict[str, QLabel] = {}
        layout.addWidget(self._rows_container, stretch=1)

        btn_row = QHBoxLayout()
        self.locate_btn = QPushButton("Locate Models Folder...", self)
        self.locate_btn.clicked.connect(self._on_locate_folder)
        self.reverify_btn = QPushButton("Re-verify Weights", self)
        self.reverify_btn.clicked.connect(lambda: self.refresh_status(verify_hash=True))
        btn_row.addWidget(self.locate_btn)
        btn_row.addWidget(self.reverify_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

        self.refresh_status(verify_hash=verify_on_open)

    def refresh_status(self, *, verify_hash: bool = True) -> list[ModelStatus]:
        """Inspect all registered models offline and update status labels."""
        self.statuses = inspect_all_models(verify_hash=verify_hash)
        for status in self.statuses:
            badge, color = _STATE_LABELS[status.state]
            size_mb = f"{status.size_bytes / (1024**2):.1f} MB" if status.size_bytes > 0 else "0 MB"
            path_str = str(status.resolved_path) if status.resolved_path else "(not found)"
            text = (
                f"<b style='color:{color};'>{badge}</b> — {status.filename} ({size_mb})<br>"
                f"Path: {path_str}<br>"
                f"Expected SHA-256: {status.expected_sha256[:16]}... | {status.detail}"
            )
            lbl = self._model_labels.get(status.name)
            if lbl is None:
                lbl = QLabel(text, self._rows_container)
                lbl.setWordWrap(True)
                self._model_labels[status.name] = lbl
                self._rows_layout.addRow(f"{status.name}:", lbl)
            else:
                lbl.setText(text)
        return self.statuses

    def _on_locate_folder(self) -> None:
        start_dir = str(self._config.resolved_models_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Locate Models Folder", start_dir)
        if not chosen:
            return
        if self._on_models_dir_changed is not None:
            self._on_models_dir_changed(chosen)
        self.refresh_status(verify_hash=True)
