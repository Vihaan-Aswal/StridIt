"""Model Weights dialog with explicit user-initiated Download/Resume (M6A-02, FR-Y01, T-I02)."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import DialogFooter, DialogHeader, StyledDialog
from stridit.app.ui.primitives import StatusPill, make_mono_font
from stridit.app.ui.tokens import (
    BG_CANVAS,
    BG_ELEVATED,
    BORDER_SUBTLE,
    RADIUS_MD,
    RADIUS_SM,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from stridit.core.config import AppConfig
from stridit.core.errors import CancelledError
from stridit.core.identity import APP_NAME
from stridit.core.models import (
    MODEL_SPECS,
    ModelStatus,
    download_model_weights,
    inspect_all_models,
)

_MODEL_DISPLAY_NAMES: dict[str, str] = {
    "edgetam": "Subject Tracker (EdgeTAM)",
    "matanyone_e": "Hair & Edge Refiner (MatAnyone-E)",
}


def _model_display_name(model_name: str) -> str:
    return _MODEL_DISPLAY_NAMES.get(model_name, model_name.replace("_", " ").title())


_STATE_PILL: dict[str, tuple[str, str]] = {
    "verified": ("Ready", "ready"),
    "missing": ("Missing", "warning"),
    "corrupt": ("Corrupt", "danger"),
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
        self.status_pills: dict[str, StatusPill] = {}
        self.details_buttons: dict[str, QPushButton] = {}
        self.details_panels: dict[str, QLabel] = {}
        self._meta_labels: dict[str, QLabel] = {}

        self.setWindowTitle(f"{APP_NAME} AI Models")
        self.setMinimumSize(620, 420)
        self.resize(680, 460)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(10)

        layout.addWidget(
            DialogHeader(
                "AI Models",
                subtitle=(
                    "Weights are verified offline via SHA-256. "
                    "Downloads only run when you click Download."
                ),
                icon_name="sparkles",
                parent=self,
            )
        )

        self.models_folder_label = QLabel("", self)
        self.models_folder_label.setWordWrap(True)
        self.models_folder_label.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-size: 11px; "
            f"background: {BG_ELEVATED}; border: 1px solid {BORDER_SUBTLE}; "
            f"border-radius: {RADIUS_SM}px; padding: 6px 10px;"
        )
        layout.addWidget(self.models_folder_label)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._cards_host = QWidget(scroll)
        self._cards_layout = QVBoxLayout(self._cards_host)
        self._cards_layout.setContentsMargins(0, 0, 4, 0)
        self._cards_layout.setSpacing(10)
        self._cards_layout.addStretch(1)
        scroll.setWidget(self._cards_host)
        layout.addWidget(scroll, stretch=1)

        self.download_status_label = QLabel("", self)
        self.download_status_label.setWordWrap(True)
        self.download_status_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self.download_status_label.setVisible(False)
        layout.addWidget(self.download_status_label)

        dl_prog_row = QHBoxLayout()
        self.download_progress = QProgressBar(self)
        self.download_progress.setRange(0, 100)
        self.download_progress.setTextVisible(False)
        self.download_progress.setFixedHeight(8)
        self.download_progress.setVisible(False)
        self.cancel_download_btn = QPushButton("Cancel Download", self)
        self.cancel_download_btn.setProperty("variant", "danger")
        self.cancel_download_btn.setVisible(False)
        self.cancel_download_btn.clicked.connect(self._on_cancel_download)
        dl_prog_row.addWidget(self.download_progress, stretch=1)
        dl_prog_row.addWidget(self.cancel_download_btn)
        layout.addLayout(dl_prog_row)

        self.locate_btn = QPushButton("Locate Folder…", self)
        self.locate_btn.clicked.connect(self._on_locate_folder)
        self.open_folder_btn = QPushButton("Open Models Folder", self)
        self.open_folder_btn.clicked.connect(self._on_open_models_folder)
        self.reverify_btn = QPushButton("Re-verify", self)
        self.reverify_btn.clicked.connect(lambda: self.refresh_status(verify_hash=True))

        self.footer = DialogFooter(
            confirm_text="Close",
            cancel_text=None,
            primary=False,
            left_widgets=[self.locate_btn, self.open_folder_btn, self.reverify_btn],
            parent=self,
        )
        self.footer.confirmed.connect(self.accept)
        layout.addWidget(self.footer)

        self._progress_sig.connect(self._on_download_progress)
        self._done_sig.connect(self._on_download_done)
        self._error_sig.connect(self._on_download_error)

        self.refresh_status(verify_hash=verify_on_open)
        with contextlib.suppress(OSError):
            self._config.resolved_models_dir().mkdir(parents=True, exist_ok=True)

    def _toggle_details(self, model_name: str) -> None:
        panel = self.details_panels.get(model_name)
        btn = self.details_buttons.get(model_name)
        if panel is None or btn is None:
            return
        show = not panel.isVisible()
        panel.setVisible(show)
        btn.setText("Technical Details ▾" if show else "Technical Details ▸")

    def refresh_status(self, *, verify_hash: bool = True) -> list[ModelStatus]:
        """Inspect all registered models offline and update studio model cards."""
        self.statuses = inspect_all_models(verify_hash=verify_hash)
        models_root = self._config.resolved_models_dir().resolve()
        mono = make_mono_font(8)
        for status in self.statuses:
            spec = MODEL_SPECS.get(status.name)
            display_name = _model_display_name(status.name)
            pill_text, pill_variant = _STATE_PILL.get(status.state, (status.state, "neutral"))
            size_mb = (
                f"{status.size_bytes / (1024**2):.1f} MB"
                if status.size_bytes > 0
                else (
                    f"{spec.size_bytes / (1024**2):.1f} MB"
                    if spec is not None and spec.size_bytes > 0
                    else "0 MB"
                )
            )
            licence = f" · {spec.licence_id}" if spec is not None and spec.licence_id else ""
            meta_str = f"{size_mb}{licence}"
            path_str = str(status.resolved_path) if status.resolved_path else "(not installed)"
            tech_str = (
                f"File: {status.filename}\n"
                f"Path: {path_str}\n"
                f"Expected SHA-256: {status.expected_sha256[:16]}… · {status.detail}"
            )

            if status.name not in self.download_buttons:
                card = QFrame(self._cards_host)
                card.setObjectName("modelCard")
                card.setStyleSheet(
                    f"QFrame#modelCard {{ background-color: {BG_ELEVATED}; "
                    f"border: 1px solid {BORDER_SUBTLE}; border-radius: {RADIUS_MD}px; }}"
                )
                c_layout = QVBoxLayout(card)
                c_layout.setContentsMargins(14, 12, 14, 10)
                c_layout.setSpacing(6)

                card_row = QHBoxLayout()
                card_row.setContentsMargins(0, 0, 0, 0)
                card_row.setSpacing(10)

                left_col = QVBoxLayout()
                left_col.setContentsMargins(0, 0, 0, 0)
                left_col.setSpacing(2)
                title_lbl = QLabel(display_name, card)
                title_lbl.setStyleSheet(
                    f"color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 600; "
                    "background: transparent; border: none;"
                )
                meta_lbl = QLabel(meta_str, card)
                meta_lbl.setStyleSheet(
                    f"color: {TEXT_SECONDARY}; font-size: 11px; "
                    "background: transparent; border: none;"
                )
                details_btn = QPushButton("Technical Details ▸", card)
                details_btn.setProperty("variant", "ghost")
                details_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                details_btn.setFixedHeight(20)
                details_btn.clicked.connect(
                    lambda _chk=False, n=status.name: self._toggle_details(n)
                )
                left_col.addWidget(title_lbl)
                left_col.addWidget(meta_lbl)
                left_col.addWidget(details_btn, alignment=Qt.AlignmentFlag.AlignLeft)
                card_row.addLayout(left_col, stretch=1)

                pill = StatusPill(pill_text, variant=pill_variant, show_dot=True, parent=card)
                pill.setFixedHeight(26)
                card_row.addWidget(pill, 0, Qt.AlignmentFlag.AlignVCenter)

                dl_btn = QPushButton("Download / Resume", card)
                dl_btn.setProperty("variant", "primary")
                dl_btn.setFixedHeight(28)
                dl_btn.clicked.connect(lambda _chk=False, n=status.name: self.start_download(n))
                card_row.addWidget(dl_btn, 0, Qt.AlignmentFlag.AlignVCenter)
                c_layout.addLayout(card_row)

                details_lbl = QLabel(tech_str, card)
                details_lbl.setFont(mono)
                details_lbl.setWordWrap(True)
                details_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                details_lbl.setStyleSheet(
                    f"background-color: {BG_CANVAS}; color: {TEXT_MUTED}; "
                    f"border: 1px solid {BORDER_SUBTLE}; border-radius: {RADIUS_SM}px; "
                    "padding: 6px 8px; font-size: 10px;"
                )
                details_lbl.setVisible(False)
                c_layout.addWidget(details_lbl)

                self._meta_labels[status.name] = meta_lbl
                self.status_pills[status.name] = pill
                self.download_buttons[status.name] = dl_btn
                self.details_buttons[status.name] = details_btn
                self.details_panels[status.name] = details_lbl
                self._cards_layout.insertWidget(self._cards_layout.count() - 1, card)
            else:
                self._meta_labels[status.name].setText(meta_str)
                self.status_pills[status.name].set_pill_text(pill_text)
                self.status_pills[status.name].set_variant(pill_variant)
                self.details_panels[status.name].setText(tech_str)

            btn = self.download_buttons[status.name]
            if status.state == "verified":
                btn.setText("Verified")
                btn.setEnabled(False)
                btn.setVisible(False)
            else:
                btn.setText("Download / Resume")
                btn.setEnabled(self._download_thread is None)
                btn.setVisible(True)

        self.models_folder_label.setText(f"Models Folder: {models_root}")
        return self.statuses

    def start_download(self, model_name: str) -> None:
        """Start an explicit user-triggered download/resume on a background thread."""
        if self._download_thread is not None and self._download_thread.is_alive():
            return
        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        for btn in self.download_buttons.values():
            btn.setEnabled(False)
        self.download_progress.setRange(0, 0)
        self.download_progress.setVisible(True)
        self.cancel_download_btn.setEnabled(True)
        self.cancel_download_btn.setVisible(True)
        display = _model_display_name(model_name)
        self.download_status_label.setText(f"Connecting to download {display}…")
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
        display = _model_display_name(model_name)
        if total > 0 and done > 0:
            if self.download_progress.maximum() == 0:
                self.download_progress.setRange(0, 100)
            pct = int((done / max(1, total)) * 100)
            self.download_progress.setValue(max(0, min(100, pct)))
            done_mb = done / (1024**2)
            total_mb = total / (1024**2)
            self.download_status_label.setText(
                f"Downloading {display} — {done_mb:.1f} / {total_mb:.1f} MB ({pct}%)"
            )
        else:
            self.download_progress.setRange(0, 0)
            self.download_status_label.setText(f"Connecting to download {display}…")

    def _on_download_done(self, model_name: str, path_str: str) -> None:
        self._download_thread = None
        self._cancel_event = None
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.download_status_label.setText(
            f"Verified {_model_display_name(model_name)} at {path_str}"
        )
        self.refresh_status(verify_hash=True)

    def _on_download_error(self, model_name: str, detail: str) -> None:
        self._download_thread = None
        self._cancel_event = None
        self.download_progress.setVisible(False)
        self.cancel_download_btn.setVisible(False)
        self.download_status_label.setText(f"⚠ {_model_display_name(model_name)}: {detail}")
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
