"""Centralized UI job state machine preventing stuck cancel/busy controls (v0.2-A, T-U02)."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from vmt.app.main_window import MainWindow


class UiJobState(StrEnum):
    """Explicit lifecycle states for foreground/background UI jobs."""

    IDLE = "idle"
    PREWARMING = "prewarming"
    TRACKING = "tracking"
    MATTING = "matting"
    EXPORTING = "exporting"
    CANCELLING = "cancelling"


class _JobUiTarget(Protocol):
    """Minimal widget surface updated by ``UiJobStateMachine``."""

    def set_tracking_active(self, active: bool) -> None: ...
    def set_tracking_cancelling(self) -> None: ...
    def set_matting_active(self, active: bool) -> None: ...
    def set_matting_cancelling(self) -> None: ...
    def set_progress_bar(self, *, visible: bool, maximum: int = 1, value: int = 0) -> None: ...
    def set_cancel_button(
        self, *, visible: bool, text: str = "Cancel", enabled: bool = True
    ) -> None: ...
    def set_jobs_text(self, text: str) -> None: ...


class UiJobStateMachine:
    """Drives all busy/progress/cancel UI controls from a single state transition table."""

    def __init__(self, target: _JobUiTarget) -> None:
        self._target = target
        self._state: UiJobState = UiJobState.IDLE
        self._previous_active: UiJobState = UiJobState.IDLE

    @property
    def state(self) -> UiJobState:
        return self._state

    @property
    def is_busy(self) -> bool:
        return self._state in (
            UiJobState.TRACKING,
            UiJobState.MATTING,
            UiJobState.EXPORTING,
            UiJobState.CANCELLING,
        )

    def begin_prewarming(self, status_text: str = "JOBS: Pre-warming AI worker...") -> None:
        if self._state != UiJobState.IDLE:
            return
        self._state = UiJobState.PREWARMING
        self._target.set_jobs_text(status_text)

    def begin_tracking(self, total: int, status_text: str = "JOBS: Tracking (0%)") -> None:
        self._state = UiJobState.TRACKING
        self._previous_active = UiJobState.TRACKING
        self._target.set_tracking_active(True)
        self._target.set_progress_bar(visible=True, maximum=max(1, total), value=0)
        self._target.set_cancel_button(visible=True, text="Cancel", enabled=True)
        self._target.set_jobs_text(status_text)

    def begin_matting(self, total: int, status_text: str = "JOBS: Matting (0%)") -> None:
        self._state = UiJobState.MATTING
        self._previous_active = UiJobState.MATTING
        self._target.set_matting_active(True)
        self._target.set_progress_bar(visible=True, maximum=max(1, total), value=0)
        self._target.set_cancel_button(visible=True, text="Cancel", enabled=True)
        self._target.set_jobs_text(status_text)

    def begin_exporting(self, total: int, status_text: str) -> None:
        self._state = UiJobState.EXPORTING
        self._previous_active = UiJobState.EXPORTING
        self._target.set_progress_bar(visible=True, maximum=max(1, total), value=0)
        self._target.set_cancel_button(visible=True, text="Cancel", enabled=True)
        self._target.set_jobs_text(status_text)

    def begin_cancelling(self) -> None:
        if self._state in (UiJobState.IDLE, UiJobState.CANCELLING):
            return
        active = self._state
        self._previous_active = active
        self._state = UiJobState.CANCELLING
        self._target.set_cancel_button(visible=True, text="Cancelling...", enabled=False)
        if active == UiJobState.TRACKING:
            self._target.set_tracking_cancelling()
        elif active == UiJobState.MATTING:
            self._target.set_matting_cancelling()
        self._target.set_jobs_text("JOBS: Cancelling...")

    def finish(self, status_text: str = "JOBS: idle") -> None:
        """Unconditionally reset all busy/cancel controls and return to IDLE."""
        self._state = UiJobState.IDLE
        self._previous_active = UiJobState.IDLE
        self._target.set_tracking_active(False)
        self._target.set_matting_active(False)
        self._target.set_progress_bar(visible=False, maximum=1, value=0)
        self._target.set_cancel_button(visible=False, text="Cancel", enabled=True)
        self._target.set_jobs_text(status_text)


class MainWindowJobUiAdapter:
    """Binds ``UiJobStateMachine`` directly to ``MainWindow`` status and tool widgets."""

    def __init__(self, win: MainWindow) -> None:
        self._win = win

    def set_tracking_active(self, active: bool) -> None:
        self._win.tools_panel.set_tracking_active(active)

    def set_tracking_cancelling(self) -> None:
        self._win.tools_panel.set_tracking_cancelling()

    def set_matting_active(self, active: bool) -> None:
        self._win.tools_panel.set_matting_active(active)

    def set_matting_cancelling(self) -> None:
        self._win.tools_panel.set_matting_cancelling()

    def set_progress_bar(self, *, visible: bool, maximum: int = 1, value: int = 0) -> None:
        self._win.export_progress_bar.setRange(0, max(1, maximum))
        self._win.export_progress_bar.setValue(value)
        self._win.export_progress_bar.setVisible(visible)

    def set_cancel_button(
        self, *, visible: bool, text: str = "Cancel", enabled: bool = True
    ) -> None:
        self._win.cancel_job_btn.setText(text)
        self._win.cancel_job_btn.setEnabled(enabled)
        has_dock_cancel = (
            self._win.tools_panel._tracking_active or self._win.tools_panel._matting_active
        )
        self._win.cancel_job_btn.setVisible(visible and not has_dock_cancel)

    def set_jobs_text(self, text: str) -> None:
        self._win.jobs_label.setText(text)
