"""Unit tests for M0-12 JobManager, cooperative/force cancel, and SleepInhibitor."""

from __future__ import annotations

import threading
import time

from stridit.core.errors import ErrorCode
from stridit.core.jobs import JobContext, JobManager, JobState, SleepInhibitor


def test_sleep_inhibitor_acquires_and_releases_on_exception() -> None:
    guard = SleepInhibitor()
    assert guard.is_active is False
    try:
        with guard:
            assert guard.is_active is True
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert guard.is_active is False


def test_job_manager_lifecycle_progress_and_sleep_guard() -> None:
    seen_states: list[JobState] = []
    seen_progress: list[int] = []
    guard_was_active = False

    with JobManager() as jm:

        def _work(ctx: JobContext) -> None:
            nonlocal guard_was_active
            guard_was_active = jm.sleep_inhibitor.is_active
            for i in range(1, 4):
                ctx.check_cancelled()
                ctx.report_progress(i, 3, eta_s=float(3 - i))
                seen_progress.append(i)

        jid = jm.submit("demo", _work)
        rec = jm.wait(jid, timeout=5.0)
        assert rec is not None
        seen_states.append(rec.state)

        assert rec.state is JobState.COMPLETED
        assert guard_was_active is True
        assert jm.sleep_inhibitor.is_active is False
        assert seen_progress == [1, 2, 3]
        assert rec.progress.fraction == 1.0


def test_job_manager_cooperative_cancel_and_force_cancel_hook() -> None:
    force_called = threading.Event()
    release_stuck = threading.Event()

    with JobManager() as jm:
        # 1. Cooperative cancel
        def _coop(ctx: JobContext) -> None:
            while not ctx.cancelled:
                time.sleep(0.01)
            ctx.check_cancelled()

        jid1 = jm.submit("coop", _coop)
        time.sleep(0.03)
        jm.cancel(jid1, kill_timeout_sec=1.0)
        rec1 = jm.wait(jid1, timeout=2.0)
        assert rec1 is not None and rec1.state is JobState.CANCELLED

        # 2. Uncooperative job triggers force-cancel hook after timeout
        def _stuck(_ctx: JobContext) -> None:
            release_stuck.wait(timeout=5.0)

        def _force() -> None:
            force_called.set()
            release_stuck.set()

        jid2 = jm.submit("stuck", _stuck, on_force_cancel=_force)
        time.sleep(0.03)
        jm.cancel(jid2, kill_timeout_sec=0.05)
        assert force_called.is_set()
        rec2 = jm.wait(jid2, timeout=2.0)
        assert rec2 is not None and rec2.state is JobState.CANCELLED


def test_job_manager_maps_unhandled_exception_to_e_internal() -> None:
    with JobManager() as jm:

        def _fail(_ctx: JobContext) -> None:
            raise ValueError("bad thing")

        jid = jm.submit("failing", _fail)
        rec = jm.wait(jid, timeout=3.0)
        assert rec is not None
        assert rec.state is JobState.FAILED
        assert rec.error is not None
        assert rec.error.code is ErrorCode.E_INTERNAL
