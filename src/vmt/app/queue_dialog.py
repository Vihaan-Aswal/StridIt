"""Render Queue dialog: view/control the persistent batch export queue (v0.4)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.core.identity import APP_NAME
from vmt.pipeline.batch_queue import BatchJob

if TYPE_CHECKING:
    from vmt.app.controllers.batch_controller import BatchController


class QueueDialog(StyledDialog):
    """Non-modal dialog listing batch jobs and driving queue controls."""

    def __init__(self, parent: QWidget | None, batch_controller: BatchController) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Render Queue")
        self.setModal(False)
        self.setMinimumWidth(760)
        self._ctrl = batch_controller
        self._store = batch_controller.store

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        hdr_lbl = QLabel("Render Queue", self)
        hdr_lbl.setStyleSheet("font-size: 14px; font-weight: 600;")
        layout.addWidget(hdr_lbl)

        # Top Toolbar: queue-level actions
        top_bar = QHBoxLayout()
        top_bar.setSpacing(6)
        self.start_btn = QPushButton("Start Queue", self)
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.clicked.connect(self._ctrl.start_queue)
        self.cancel_current_btn = QPushButton("Cancel Current", self)
        self.cancel_current_btn.clicked.connect(self._ctrl.cancel_current)
        self.cancel_queue_btn = QPushButton("Cancel Queue", self)
        self.cancel_queue_btn.setProperty("variant", "danger")
        self.cancel_queue_btn.setEnabled(False)
        self.cancel_queue_btn.clicked.connect(self._ctrl.cancel_all)
        top_bar.addWidget(self.start_btn)
        top_bar.addWidget(self.cancel_current_btn)
        top_bar.addWidget(self.cancel_queue_btn)
        top_bar.addStretch(1)
        self.clear_finished_btn = QPushButton("Clear Finished", self)
        self.clear_finished_btn.clicked.connect(self._on_clear_finished)
        top_bar.addWidget(self.clear_finished_btn)
        layout.addLayout(top_bar)

        self.empty_label = QLabel(
            "No exports queued — use Export → Add to Queue to batch renders.",
            self,
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setProperty("role", "muted")
        self.empty_label.setMinimumHeight(44)
        layout.addWidget(self.empty_label)

        self.table = QTableWidget(0, 6, self)
        self.table.setHorizontalHeaderLabels(
            ["Label / Project", "Mode", "Preset", "Status", "Progress (%)", "Notes / Error"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, stretch=1)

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
        for row, job in enumerate(jobs):
            values = [
                job.label,
                self._mode_display(job),
                job.preset_id,
                job.status,
                f"{job.progress * 100:.0f}",
                job.error_message,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, job.job_id)
                    item.setToolTip(job.project_path)
                self.table.setItem(row, col, item)
            if job.job_id == selected_id:
                new_row = row
        if new_row >= 0:
            self.table.selectRow(new_row)
        self._refresh_buttons()

    def _refresh_buttons(self, *_args: object) -> None:
        running = self._ctrl.is_running
        jobs = self._store.list_jobs()
        self.empty_label.setVisible(len(jobs) == 0)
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
        target = self._output_dir(self._selected_job())
        if target is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))
