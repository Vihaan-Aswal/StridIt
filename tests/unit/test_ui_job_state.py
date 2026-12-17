"""Unit tests for UiJobStateMachine transitions and stuck-cancel prevention (v0.2-A)."""

from __future__ import annotations

from typing import Any

from stridit.app.controllers.job_state import UiJobState, UiJobStateMachine


class _FakeUiTarget:
    def __init__(self) -> None:
        self.tracking_active = False
        self.tracking_cancelling = False
        self.matting_active = False
        self.matting_cancelling = False
        self.progress_visible = False
        self.progress_max = 1
        self.progress_val = 0
        self.cancel_visible = False
        self.cancel_text = "Cancel"
        self.cancel_enabled = True
        self.jobs_text = "JOBS: idle"

    def set_tracking_active(self, active: bool) -> None:
        self.tracking_active = active
        if not active:
            self.tracking_cancelling = False

    def set_tracking_cancelling(self) -> None:
        self.tracking_cancelling = True

    def set_matting_active(self, active: bool) -> None:
        self.matting_active = active
        if not active:
            self.matting_cancelling = False

    def set_matting_cancelling(self) -> None:
        self.matting_cancelling = True

    def set_progress_bar(self, *, visible: bool, maximum: int = 1, value: int = 0) -> None:
        self.progress_visible = visible
        self.progress_max = maximum
        self.progress_val = value

    def set_cancel_button(
        self, *, visible: bool, text: str = "Cancel", enabled: bool = True
    ) -> None:
        self.cancel_visible = visible
        self.cancel_text = text
        self.cancel_enabled = enabled

    def set_jobs_text(self, text: str) -> None:
        self.jobs_text = text


def _state(sm: UiJobStateMachine) -> UiJobState:
    return sm.state


def _busy(sm: UiJobStateMachine) -> bool:
    return sm.is_busy


def test_ui_job_state_machine_all_lifecycle_transitions() -> None:
    target: Any = _FakeUiTarget()
    sm = UiJobStateMachine(target)
    assert _state(sm) == UiJobState.IDLE
    assert not _busy(sm)

    # Prewarming does not lock UI as busy
    sm.begin_prewarming()
    assert _state(sm) == UiJobState.PREWARMING
    assert not _busy(sm)

    # Tracking -> Cancelling -> Finish
    sm.begin_tracking(100)
    assert _state(sm) == UiJobState.TRACKING
    assert _busy(sm)
    assert target.tracking_active and target.cancel_visible and target.cancel_text == "Cancel"

    sm.begin_cancelling()
    assert _state(sm) == UiJobState.CANCELLING
    assert target.tracking_cancelling and target.cancel_text == "Cancelling..."
    assert not target.cancel_enabled

    sm.finish("JOBS: Track cancelled")
    assert _state(sm) == UiJobState.IDLE
    assert not target.tracking_active and not target.tracking_cancelling
    assert not target.cancel_visible and target.cancel_text == "Cancel" and target.cancel_enabled
    assert target.jobs_text == "JOBS: Track cancelled"

    # Matting -> Cancelling -> Finish
    sm.begin_matting(24)
    assert _state(sm) == UiJobState.MATTING
    assert target.matting_active
    sm.begin_cancelling()
    assert target.matting_cancelling
    sm.finish("JOBS: Matting cancelled")
    assert _state(sm) == UiJobState.IDLE
    assert not target.matting_active and not target.matting_cancelling

    # Exporting -> Finish
    sm.begin_exporting(48, "JOBS: Exporting out.mov (0%)")
    assert _state(sm) == UiJobState.EXPORTING
    assert target.cancel_visible and target.cancel_enabled
    sm.finish("JOBS: Exported out.mov")
    assert _state(sm) == UiJobState.IDLE
    assert not target.progress_visible and not target.cancel_visible
