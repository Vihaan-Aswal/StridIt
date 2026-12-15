"""Model Weights dialog with explicit user-initiated Download/Resume (M6A-02, FR-Y01, T-I02)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.core.config import AppConfig
from vmt.core.errors import CancelledError
from vmt.core.identity import APP_NAME
from vmt.core.models import (
    MODEL_SPECS,
    ModelStatus,
    download_model_weights,
    inspect_all_models,
)

_STATE_LABELS = {
    "verified": ("Verified (SHA-256 OK)", "#6cd97e"),
    "missing": ("Missing", "#f0b860"),
    "corrupt": ("Corrupt (SHA-256 mismatch)", "#f07070"),
}


class ModelManagerDialog(StyledDialog):
    """Offline-first model weight inspector with explicit opt-in Download / Resume."""

    _progress_sig = Signal(str, int, int)
    _done_sig = Signal(str, str)
    _error_sig = Signal(str, str)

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
        self._cancel_event: threading.Event | None = None
        self._download_thread: threading.Thread | None = None
        self.download_buttons: dict[str, QPushButton] = {}

        self.setWindowTitle(f"{APP_NAME} Model Weights")
        self.resize(700, 440)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        intro = QLabel(
            "AI weights are verified strictly offline via SHA-256. No network traffic occurs "
            "unless you explicitly click Download / Resume below.",
            self,
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.models_folder_label = QLabel("", self)
        self.models_folder_label.setWordWrap(True)
        self.models_folder_label.setStyleSheet("color: #b8c0cc; font-size: 11px;")
        layout.addWidget(self.models_folder_label)

        self._rows_container = QGroupBox("Registered Models", self)
        self._rows_layout = QFormLayout(self._rows_container)
        self._model_labels: dict[str, QLabel] = {}
        layout.addWidget(self._rows_container, stretch=1)

        self.download_status_label = QLabel("", self)
        self.download_status_label.setWordWrap(True)
        self.download_status_label.setVisible(False)
        layout.addWidget(self.download_status_label)

        dl_prog_row = QHBoxLayout()
        self.download_progress = QProgressBar(self)
        self.download_progress.setRange(0, 100)
        self.download_progress.setVisible(False)
        self.cancel_download_btn = QPushButton("Cancel Download", self)
        self.cancel_download_btn.setVisible(False)
        self.cancel_download_btn.clicked.connect(self._on_cancel_download)
        dl_prog_row.addWidget(self.download_progress, stretch=1)
        dl_prog_row.addWidget(self.cancel_download_btn)
        layout.addLayout(dl_prog_row)

        btn_row = QHBoxLayout()
        self.locate_btn = QPushButton("Locate Models Folder...", self)
        self.locate_btn.clicked.connect(self._on_locate_folder)
        self.open_folder_btn = QPushButton("Open Models Folder", self)
        self.open_folder_btn.clicked.connect(self._on_open_models_folder)
        self.reverify_btn = QPushButton("Re-verify Weights", self)
        self.reverify_btn.clicked.connect(lambda: self.refresh_status(verify_hash=True))
        btn_row.addWidget(self.locate_btn)
        btn_row.addWidget(self.open_folder_btn)
        btn_row.addWidget(self.reverify_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

        self._progress_sig.connect(self._on_download_progress)
        self._done_sig.connect(self._on_download_done)
        self._error_sig.connect(self._on_download_error)

        self.refresh_status(verify_hash=verify_on_open)
        with contextlib.suppress(OSError):
            self._config.resolved_models_dir().mkdir(parents=True, exist_ok=True)

    def refresh_status(self, *, verify_hash: bool = True) -> list[ModelStatus]:
        """Inspect all registered models offline and update status labels."""
        self.statuses = inspect_all_models(verify_hash=verify_hash)
        models_root = self._config.resolved_models_dir().resolve()
        any_fallback = False
        for status in self.statuses:
            spec = MODEL_SPECS.get(status.name)
            badge, color = _STATE_LABELS[status.state]
            size_mb = (
                f"{status.size_bytes / (1024**2):.1f} MB"
                if status.size_bytes > 0
                else (
                    f"expected {spec.size_bytes / (1024**2):.1f} MB"
                    if spec is not None and spec.size_bytes > 0
                    else "0 MB"
                )
            )
            licence = f" | {spec.licence_id}" if spec is not None and spec.licence_id else ""
            fallback_note = ""
            if status.resolved_path is not None:
                try:
                    status.resolved_path.resolve().relative_to(models_root)
                except ValueError:
                    fallback_note = " (fallback path)"
                    any_fallback = True
            path_str = (
                f"{status.resolved_path}{fallback_note}" if status.resolved_path else "(not found)"
            )
            text = (
                f"<b style='color:{color};'>{badge}</b> — "
                f"{status.filename} ({size_mb}{licence})<br>"
                f"Path: {path_str}<br>"
                f"Expected SHA-256: {status.expected_sha256[:16]}... | {status.detail}"
            )
            lbl = self._model_labels.get(status.name)
            if lbl is None:
                row_w = QWidget(self._rows_container)
                row_l = QHBoxLayout(row_w)
                row_l.setContentsMargins(0, 0, 0, 0)
                lbl = QLabel(text, row_w)
                lbl.setWordWrap(True)
                dl_btn = QPushButton("Download / Resume", row_w)
                dl_btn.clicked.connect(lambda _chk=False, n=status.name: self.start_download(n))
                row_l.addWidget(lbl, stretch=1)
                row_l.addWidget(dl_btn)
                self._model_labels[status.name] = lbl
                self.download_buttons[status.name] = dl_btn
                self._rows_layout.addRow(f"{status.name}:", row_w)
            else:
                lbl.setText(text)
            btn = self.download_buttons.get(status.name)
            if btn is not None:
                if status.state == "verified":
                    btn.setText("Verified")
                    btn.setEnabled(False)
                else:
                    btn.setText("Download / Resume")
                    btn.setEnabled(self._download_thread is None)
        folder_note = (
            " (Note: some weights are currently resolved from a fallback path outside this folder, "
            "so this folder may appear empty.)"
            if any_fallback
            else ""
        )
        self.models_folder_label.setText(f"Models Folder: {models_root}{folder_note}")
        return self.statuses

    def start_download(self, model_name: str) -> None:
        """Start an explicit user-triggered download/resume on a background thread."""
        if self._download_thread is not None and self._download_thread.is_alive():
            return
        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        for btn in self.download_buttons.values():
            btn.setEnabled(False)
        self.download_progress.setValue(0)
        self.download_progress.setVisible(True)
        self.cancel_download_btn.setEnabled(True)
        self.cancel_download_btn.setVisible(True)
        self.download_status_label.setText(f"Downloading {model_name}...")
        self.download_status_label.setVisible(True)

        dest_dir = self._config.resolved_models_dir()

        def _worker() -> None:
            try:
                path = download_model_weights(
                    model_name,
                    dest_dir=dest_dir,
                    on_progress=lambda done, total: self._progress_sig.emit(
                        model_name, done, total
                    ),
                    cancel_event=cancel_ev,
                )
                self._done_sig.emit(model_name, str(path))
            except CancelledError:
                self._error_sig.emit(
                    model_name, "Download paused/cancelled. Click Download / Resume to continue."
                )
            except Exception as exc:
                self._error_sig.emit(model_name, str(exc))

        self._download_thread = threading.Thread(
            target=_worker, name=f"vmt-dl-{model_name}", daemon=True
        )
        self._download_thread.start()

    def _on_cancel_download(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self.cancel_download_btn.setEnabled(False)

    def _on_download_progress(self, model_name: str, done: int, total: int) -> None:
        pct = int((done / max(1, total)) * 100) if total > 0 else 0
        self.download_progress.setValue(max(0, min(100, pct)))
        done_mb = done / (1024**2)
        total_mb = total / (1024**2)
        self.download_status_label.setText(
            f"Downloading {model_name}: {done_mb:.1f} / {total_mb:.1f} MB ({pct}%)"
        )

    def _on_download_done(self, model_name: str, path_str: str) -> None:
        self._download_thread = None
        self._cancel_event = None
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.download_status_label.setText(f"Verified {model_name} at {path_str}")
        self.refresh_status(verify_hash=True)

    def _on_download_error(self, model_name: str, detail: str) -> None:
        self._download_thread = None
        self._cancel_event = None
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.download_status_label.setText(f"⚠ {model_name}: {detail}")
        self.refresh_status(verify_hash=True)

    def _on_open_models_folder(self) -> None:
        models_dir = self._config.resolved_models_dir()
        with contextlib.suppress(OSError):
            models_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(models_dir)))

    def _on_locate_folder(self) -> None:
        start_dir = str(self._config.resolved_models_dir())
        chosen = QFileDialog.getExistingDirectory(self, "Locate Models Folder", start_dir)
        if not chosen:
            return
        self._config = replace(self._config, models_dir=chosen)
        if self._on_models_dir_changed is not None:
            self._on_models_dir_changed(chosen)
        self.refresh_status(verify_hash=True)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        if self._download_thread is not None and self._download_thread.is_alive():
            self._download_thread.join(timeout=1.5)
        super().closeEvent(event)
