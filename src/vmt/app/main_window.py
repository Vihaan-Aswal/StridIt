"""Application shell: single main window, dark theme, lifecycle, settings (M0-11, FR-Y09).

Layout follows docs/07 §1:
- Menu bar (File, Edit, View, Help) + GPU readiness indicator
- Left: Tools placeholder | Center: Viewer placeholder | Right: Inspector placeholder
- Bottom: Timeline placeholder + Jobs & Disk status bar

Instance policy (M0-11):
Single main window per process; multiple instances are safe because each open
video acquires an exclusive ``session.lock`` in its own session directory.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QCloseEvent, QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from vmt.core.config import AppConfig, load_config, save_config
from vmt.core.hardware import HardwareReport, probe_hardware
from vmt.core.identity import APP_TITLE
from vmt.core.jobs import JobManager
from vmt.core.supervisor import WorkerSupervisor
from vmt.core.workspace import SessionHandle, WorkspaceManager

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def apply_dark_palette(app: QApplication) -> None:
    """Apply a clean dark palette suitable for video masking review."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(30, 30, 34))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Base, QColor(22, 22, 26))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(38, 38, 44))
    palette.setColor(QPalette.ColorRole.Text, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Button, QColor(45, 45, 52))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(235, 235, 240))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(64, 132, 224))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    app.setPalette(palette)


def _make_placeholder_panel(title: str, subtitle: str) -> QFrame:
    frame = QFrame()
    frame.setFrameShape(QFrame.Shape.StyledPanel)
    layout = QVBoxLayout(frame)
    heading = QLabel(title)
    heading.setStyleSheet("font-weight: bold;")
    body = QLabel(subtitle)
    body.setAlignment(Qt.AlignmentFlag.AlignCenter)
    layout.addWidget(heading)
    layout.addWidget(body, stretch=1)
    return frame


class MainWindow(QMainWindow):
    """Primary single-window application shell (docs/07 §1)."""

    def __init__(
        self,
        *,
        config: AppConfig | None = None,
        workspace: WorkspaceManager | None = None,
        supervisor: WorkerSupervisor | None = None,
        jobs: JobManager | None = None,
        hardware_report: HardwareReport | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1280, 760)

        self.workspace = workspace if workspace is not None else WorkspaceManager()
        # Sweep orphan sessions & stale .partial exports on startup (FR-S02)
        self.startup_sweep = self.workspace.sweep_orphans()

        self.config: AppConfig = config if config is not None else load_config()
        self.supervisor = supervisor if supervisor is not None else WorkerSupervisor()
        self.jobs = jobs if jobs is not None else JobManager()
        self.hardware: HardwareReport = (
            hardware_report
            if hardware_report is not None
            else probe_hardware(self.workspace.data_root)
        )
        self._active_session: SessionHandle | None = None
        self._cleaned_up = False

        self._build_menus()
        self._build_body()
        self._build_status_bar()

    def _build_menus(self) -> None:
        mb = self.menuBar()
        file_menu = mb.addMenu("&File")
        exit_action = QAction("E&xit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        mb.addMenu("&Edit")
        mb.addMenu("&View")
        mb.addMenu("&Help")

        # GPU readiness corner widget (docs/07 §1)
        gpu = self.hardware.selected_gpu
        if self.hardware.ai_ready and gpu is not None:
            gpu_text = f"GPU: ● ready ({gpu.name})"
        elif gpu is not None:
            gpu_text = f"GPU: ○ driver/VRAM warning ({gpu.name})"
        else:
            gpu_text = "GPU: ○ unavailable"
        self.gpu_label = QLabel(gpu_text)
        self.gpu_label.setContentsMargins(8, 0, 12, 0)
        mb.setCornerWidget(self.gpu_label, Qt.Corner.TopRightCorner)

    def _build_body(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.tools_panel = _make_placeholder_panel(
            "TOOLS", "Point (+/−) · Box · Brush · Eraser\nFeather · Size"
        )
        self.viewer_panel = _make_placeholder_panel(
            "VIEWER", "Open a video (Ctrl+O) to begin masking."
        )
        self.inspector_panel = _make_placeholder_panel(
            "INSPECTOR", "Source info · Warnings\nQuality · Detail · Edge filter"
        )
        splitter.addWidget(self.tools_panel)
        splitter.addWidget(self.viewer_panel)
        splitter.addWidget(self.inspector_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 4)
        splitter.setStretchFactor(2, 1)

        self.timeline_bar = QFrame(central)
        self.timeline_bar.setFrameShape(QFrame.Shape.StyledPanel)
        tl_layout = QHBoxLayout(self.timeline_bar)
        tl_layout.addWidget(QLabel("◀ ▶"))
        tl_layout.addWidget(QLabel("Timeline slider & mask-state strip"), stretch=1)
        tl_layout.addWidget(QLabel("frame 0000 / 0000 | 00:00:00"))

        root_layout.addWidget(splitter, stretch=1)
        root_layout.addWidget(self.timeline_bar)
        self.setCentralWidget(central)

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        self.jobs_label = QLabel("JOBS: idle")
        self.disk_label = QLabel(f"Disk: {self.hardware.data_root_free_gb:.1f} GB free")
        sb.addWidget(self.jobs_label, stretch=1)
        sb.addPermanentWidget(self.disk_label)
        self.setStatusBar(sb)

    def update_config(self, new_config: AppConfig) -> None:
        """Replace in-memory config and persist immediately."""
        self.config = new_config
        save_config(self.config)

    def shutdown_services(self) -> None:
        """Persist settings, cancel jobs, stop workers, and close active session."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        try:
            save_config(self.config)
        except Exception:
            logger.exception("Failed to persist config on exit")
        self.jobs.shutdown()
        self.supervisor.shutdown_all()
        if self._active_session is not None:
            self._active_session.close(keep_session_for_resume=self.config.keep_session_for_resume)
            self._active_session = None

    def closeEvent(self, event: QCloseEvent) -> None:
        self.shutdown_services()
        super().closeEvent(event)
