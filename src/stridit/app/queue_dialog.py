"""Render Queue dialog: view/control the persistent batch export queue (v0.4)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import DialogHeader, StyledDialog
from stridit.app.ui.icons import make_icon
from stridit.app.ui.primitives import Divider, StatusPill
from stridit.app.ui.tokens import TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY
from stridit.core.identity import APP_NAME
from stridit.core.paths import reveal_in_explorer
from stridit.pipeline.batch_queue import BatchJob
from stridit.pipeline.presets import MATTE_PRESETS

if TYPE_CHECKING:
    from stridit.app.controllers.batch_controller import BatchController


_STATUS_DISPLAY: dict[str, tuple[str, str]] = {
    "pending": ("Queued", "neutral"),
    "running": ("Running", "info"),
    "completed": ("Completed", "ready"),
    "failed": ("Failed", "danger"),
    "cancelled": ("Canceled", "warning"),
}


def _human_preset_label(preset_id: str) -> str:
    spec = MATTE_PRESETS.get(preset_id)
    if spec is not None:
        return spec.label
    return preset_id.replace("_", " ").title()


class QueueDialog(StyledDialog):
    """Non-modal dialog listing batch jobs and driving queue controls."""

    def __init__(self, parent: QWidget | None, batch_controller: BatchController) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Render Queue")
        self.setModal(False)
        self.setMinimumWidth(780)
        self.setMinimumHeight(400)
        self._ctrl = batch_controller
        self._store = batch_controller.store

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        self.header = DialogHeader(
            "Render Queue",
            subtitle="Ready to batch export",
            icon_name="export",
            parent=self,
        )
        layout.addWidget(self.header)

        # Top Toolbar: queue-level actions
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.start_btn = QPushButton("Start Queue", self)
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.clicked.connect(self._ctrl.start_queue)
        self.cancel_current_btn = QPushButton("Cancel Current", self)
        self.cancel_current_btn.clicked.connect(self._ctrl.cancel_current)
        self.cancel_queue_btn = QPushButton("Cancel Queue", self)
        self.cancel_queue_btn.setEnabled(False)
        self.cancel_queue_btn.clicked.connect(self._ctrl.cancel_all)
        top_bar.addWidget(self.start_btn)
        top_bar.addWidget(self.cancel_current_btn)
        top_bar.addWidget(self.cancel_queue_btn)
        top_bar.addStretch(1)
        self.clear_finished_btn = QPushButton("Clear Finished", self)
        self.clear_finished_btn.setProperty("variant", "ghost")
        self.clear_finished_btn.clicked.connect(self._on_clear_finished)
        top_bar.addWidget(self.clear_finished_btn)
        layout.addLayout(top_bar)

        # Stacked content: swaps cleanly between studio empty state and styled table
        self.content_stack = QStackedWidget(self)

        empty_page = QWidget(self.content_stack)
        empty_layout = QVBoxLayout(empty_page)
        empty_layout.setContentsMargins(24, 32, 24, 32)
        empty_layout.setSpacing(8)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        empty_icon = QLabel(empty_page)
        empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_icon.setPixmap(make_icon("export", 28, TEXT_MUTED).pixmap(28, 28))
        empty_layout.addWidget(empty_icon)

        empty_title = QLabel("No exports queued", empty_page)
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_title.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 14px; font-weight: 600;")
        empty_layout.addWidget(empty_title)

        self.empty_label = QLabel(
            "Use Export → Add to Queue to batch multiple renders.",
            empty_page,
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        empty_layout.addWidget(self.empty_label)
        self.content_stack.addWidget(empty_page)

        self.table = QTableWidget(0, 6, self.content_stack)
        self.table.setHorizontalHeaderLabels(
            ["Label / Project", "Mode", "Preset", "Status", "Progress", "Notes / Error"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(34)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(4, 96)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.content_stack.addWidget(self.table)
        layout.addWidget(self.content_stack, stretch=1)

        layout.addWidget(Divider(Qt.Orientation.Horizontal, self))

        # Row / Selection Footer
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.move_up_btn = QPushButton("Move Up", self)
        self.move_up_btn.clicked.connect(self._on_move_up)
        self.move_down_btn = QPushButton("Move Down", self)
        self.move_down_btn.clicked.connect(self._on_move_down)
        self.retry_btn = QPushButton("Retry", self)
        self.retry_btn.clicked.connect(self._on_retry)
        self.remove_btn = QPushButton("Remove", self)
        self.remove_btn.clicked.connect(self._on_remove)
        self.open_output_btn = QPushButton("Open Output Folder", self)
        self.open_output_btn.clicked.connect(self._on_open_output)
        self.close_btn = QPushButton("Close", self)
        self.close_btn.clicked.connect(self.close)
        for btn in (
            self.move_up_btn,
            self.move_down_btn,
            self.retry_btn,
            self.remove_btn,
            self.open_output_btn,
        ):
            btn_row.addWidget(btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.close_btn)
        layout.addLayout(btn_row)
        self.setTabOrder(self.start_btn, self.cancel_current_btn)
        self.setTabOrder(self.cancel_current_btn, self.cancel_queue_btn)
        self.setTabOrder(self.cancel_queue_btn, self.clear_finished_btn)
        self.setTabOrder(self.clear_finished_btn, self.table)
        self.setTabOrder(self.table, self.move_up_btn)
        self.setTabOrder(self.move_up_btn, self.move_down_btn)
        self.setTabOrder(self.move_down_btn, self.retry_btn)
        self.setTabOrder(self.retry_btn, self.remove_btn)
        self.setTabOrder(self.remove_btn, self.open_output_btn)
        self.setTabOrder(self.open_output_btn, self.close_btn)

        selection_model = self.table.selectionModel()
        if selection_model is not None:
            selection_model.currentRowChanged.connect(self._refresh_buttons)
        self._ctrl.queue_changed.connect(self.refresh)
        self._ctrl.batch_state_changed.connect(self._on_batch_state_changed)
        self.refresh()

    def _on_batch_state_changed(self, _running: bool) -> None:
        self.refresh()

    # -- data ---------------------------------------------------------------

    def _row_job_id(self, row: int) -> str | None:
        item = self.table.item(row, 0)
        if item is None:
            return None
        raw = item.data(Qt.ItemDataRole.UserRole)
        return str(raw) if raw else None

    def _selected_job(self) -> BatchJob | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        job_id = self._row_job_id(row)
        if not job_id:
            return None
        return self._store.get_job(job_id)

    @staticmethod
    def _mode_display(job: BatchJob) -> str:
        return "Matte + Export" if job.batch_mode == "matte_and_export" else "Export Only"

    def refresh(self) -> None:
        selected_id = self._row_job_id(self.table.currentRow())
        jobs = self._store.list_jobs()
        self.table.setRowCount(len(jobs))
        new_row = -1
        transparent = QColor(0, 0, 0, 0)
        for row, job in enumerate(jobs):
            pct = max(0, min(100, round(job.progress * 100)))
            values = [
                job.label,
                self._mode_display(job),
                job.preset_id,
                job.status,
                str(pct),
                job.error_message,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, job.job_id)
                    item.setToolTip(job.project_path)
                elif col in (2, 3, 4):
                    item.setForeground(transparent)
                self.table.setItem(row, col, item)

            # Col 2: Human preset label
            preset_lbl = QLabel(_human_preset_label(job.preset_id), self.table)
            preset_lbl.setStyleSheet(
                f"color: {TEXT_PRIMARY}; background: transparent; padding: 0 6px;"
            )
            self.table.setCellWidget(row, 2, preset_lbl)

            # Col 3: Semantic StatusPill
            status_text, status_variant = _STATUS_DISPLAY.get(
                job.status, (job.status.title(), "neutral")
            )
            pill_host = QWidget(self.table)
            pill_layout = QHBoxLayout(pill_host)
            pill_layout.setContentsMargins(4, 2, 4, 2)
            pill_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
            pill_layout.addWidget(
                StatusPill(status_text, variant=status_variant, show_dot=True, parent=pill_host)
            )
            self.table.setCellWidget(row, 3, pill_host)

            # Col 4: Inline progress bar
            prog_host = QWidget(self.table)
            prog_layout = QHBoxLayout(prog_host)
            prog_layout.setContentsMargins(6, 0, 6, 0)
            bar = QProgressBar(prog_host)
            bar.setRange(0, 100)
            bar.setValue(pct)
            bar.setFixedHeight(8)
            bar.setTextVisible(False)
            prog_layout.addWidget(bar)
            self.table.setCellWidget(row, 4, prog_host)

            if job.job_id == selected_id:
                new_row = row
        if new_row >= 0:
            self.table.selectRow(new_row)
        if self.header.subtitle_label is not None:
            n = len(jobs)
            self.header.subtitle_label.setText(
                "Ready to batch export"
                if n == 0
                else ("1 job queued" if n == 1 else f"{n} jobs queued")
            )
        self._refresh_buttons()

    def _refresh_buttons(self, *_args: object) -> None:
        running = self._ctrl.is_running
        jobs = self._store.list_jobs()
        self.content_stack.setCurrentIndex(0 if len(jobs) == 0 else 1)
        self.start_btn.setEnabled(not running and any(j.status == "pending" for j in jobs))
        self.cancel_current_btn.setEnabled(running)
        self.cancel_queue_btn.setEnabled(running)
        self.cancel_queue_btn.setProperty("variant", "danger" if running else "")
        self.cancel_queue_btn.style().unpolish(self.cancel_queue_btn)
        self.cancel_queue_btn.style().polish(self.cancel_queue_btn)

        row = self.table.currentRow()
        job = jobs[row] if 0 <= row < len(jobs) else None
        self.move_up_btn.setEnabled(job is not None and job.status == "pending" and row > 0)
        self.move_down_btn.setEnabled(
            job is not None and job.status == "pending" and row < len(jobs) - 1
        )
        self.retry_btn.setEnabled(job is not None and job.status in ("failed", "cancelled"))
        self.remove_btn.setEnabled(job is not None and job.status != "running")
        self.clear_finished_btn.setEnabled(
            any(j.status in ("completed", "failed", "cancelled") for j in jobs)
        )
        self.open_output_btn.setEnabled(self._output_dir(job) is not None)

    # -- actions --------------------------------------------------------------

    def _on_move_up(self) -> None:
        job = self._selected_job()
        if job is not None:
            self._ctrl.move_up(job.job_id)

    def _on_move_down(self) -> None:
        job = self._selected_job()
        if job is not None:
            self._ctrl.move_down(job.job_id)

    def _on_retry(self) -> None:
        job = self._selected_job()
        if job is not None:
            self._ctrl.retry_job(job.job_id)

    def _on_remove(self) -> None:
        job = self._selected_job()
        if job is not None:
            self._ctrl.remove_job(job.job_id)

    def _on_clear_finished(self) -> None:
        self._ctrl.clear_finished()

    @staticmethod
    def _output_dir(job: BatchJob | None) -> Path | None:
        if job is None or not job.output_paths:
            return None
        first = Path(job.output_paths[0])
        target = first if first.is_dir() else first.parent
        return target if target.exists() else None

    def _on_open_output(self) -> None:
        job = self._selected_job()
        if job is None or not job.output_paths:
            return
        reveal_in_explorer(Path(job.output_paths[0]))
