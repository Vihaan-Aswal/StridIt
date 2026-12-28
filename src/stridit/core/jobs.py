"""Asynchronous job manager and Windows sleep prevention (M0-12, FR-Y08, NFR-P7, T-U06).

Design note (M0-12):
Jobs are strictly ephemeral in v1 and are NOT persisted across application
restarts. Closing the application cancels active jobs and releases the Windows
sleep inhibitor cleanly.
"""

from __future__ import annotations

import ctypes
import logging
import queue
import statistics
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from stridit.core.errors import CancelledError, VmtError, exception_to_vmt_error

logger = logging.getLogger(__name__)

# Win32 SetThreadExecutionState flags (FR-Y08, T-U06)
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class JobProgress:
    done: int = 0
    total: int = 0
    eta_s: float | None = None
    message: str = ""

    @property
    def fraction(self) -> float:
        if self.total <= 0:
            return 0.0
        return max(0.0, min(1.0, self.done / self.total))


@dataclass
class JobRecord:
    job_id: str
    name: str
    uses_gpu: bool = False
    state: JobState = JobState.QUEUED
    progress: JobProgress = field(default_factory=JobProgress)
    error: VmtError | None = None
    created_at: float = field(default_factory=time.monotonic)
    started_at: float | None = None
    finished_at: float | None = None


class SleepInhibitor:
    """Reference-counted Win32 sleep-prevention guard (FR-Y08, T-U06).

    Calls ``SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`` when
    the first holder acquires, and restores ``ES_CONTINUOUS`` when the last
    holder releases. Guaranteed to release on completion, cancel, or exception.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._count = 0

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._count > 0

    def _set_state(self, flags: int) -> None:
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(flags)
        except Exception:
            logger.debug("SetThreadExecutionState(%#x) failed", flags, exc_info=True)

    def acquire(self) -> None:
        with self._lock:
            self._count += 1
            if self._count == 1:
                self._set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)

    def release(self) -> None:
        with self._lock:
            if self._count <= 0:
                return
            self._count -= 1
            if self._count == 0:
                self._set_state(ES_CONTINUOUS)

    def __enter__(self) -> SleepInhibitor:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.release()


class JobContext:
    """Passed to a running job callable for progress reporting and cooperative cancel."""

    def __init__(
        self,
        job_id: str,
        cancel_event: threading.Event,
        on_progress: Callable[[JobProgress], None],
    ) -> None:
        self.job_id = job_id
        self._cancel_event = cancel_event
        self._on_progress = on_progress

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise CancelledError("Job cancelled")

    def report_progress(
        self,
        done: int,
        total: int,
        *,
        eta_s: float | None = None,
        message: str = "",
    ) -> None:
        self._on_progress(JobProgress(done=done, total=total, eta_s=eta_s, message=message))


JobCallable = Callable[[JobContext], None]
JobUpdateCallback = Callable[[JobRecord], None]


@dataclass
class _QueuedJob:
    record: JobRecord
    fn: JobCallable | None
    cancel_event: threading.Event
    done_event: threading.Event
    on_force_cancel: Callable[[], None] | None


_MAX_JOB_HISTORY = 200


class JobManager:
    """Single-queue asynchronous job runner with sleep prevention and cancel timeout."""

    def __init__(
        self,
        *,
        sleep_inhibitor: SleepInhibitor | None = None,
        on_update: JobUpdateCallback | None = None,
    ) -> None:
        self._sleep = sleep_inhibitor if sleep_inhibitor is not None else SleepInhibitor()
        self._on_update = on_update
        self._lock = threading.Lock()
        self._jobs: dict[str, _QueuedJob] = {}
        self._queue: queue.Queue[_QueuedJob | None] = queue.Queue()
        self._stop = False
        self._worker = threading.Thread(
            target=self._run_loop,
            name="vmt-job-runner",
            daemon=True,
        )
        self._worker.start()

    @property
    def sleep_inhibitor(self) -> SleepInhibitor:
        return self._sleep

    def submit(
        self,
        name: str,
        fn: JobCallable,
        *,
        uses_gpu: bool = False,
        on_force_cancel: Callable[[], None] | None = None,
    ) -> str:
        """Enqueue a new ephemeral job and return its ``job_id``."""
        job_id = uuid.uuid4().hex[:10]
        record = JobRecord(job_id=job_id, name=name, uses_gpu=uses_gpu)
        item = _QueuedJob(
            record=record,
            fn=fn,
            cancel_event=threading.Event(),
            done_event=threading.Event(),
            on_force_cancel=on_force_cancel,
        )
        with self._lock:
            self._jobs[job_id] = item
        self._notify(record)
        self._queue.put(item)
        return job_id

    def get_record(self, job_id: str) -> JobRecord | None:
        with self._lock:
            item = self._jobs.get(job_id)
            return item.record if item is not None else None

    def cancel(self, job_id: str, *, kill_timeout_sec: float = 1.0) -> bool:
        """Request cooperative cancel; invoke ``on_force_cancel`` if not done in time."""
        with self._lock:
            item = self._jobs.get(job_id)
            if item is None:
                return False
            item.cancel_event.set()
            if item.record.state in (JobState.COMPLETED, JobState.CANCELLED, JobState.FAILED):
                return True
            force_cb = item.on_force_cancel

        if not item.done_event.wait(timeout=kill_timeout_sec):
            if force_cb is not None:
                try:
                    force_cb()
                except Exception:
                    logger.exception("Force-cancel hook failed for job %s", job_id)
            item.done_event.wait(timeout=2.0)
        return True

    def wait(self, job_id: str, *, timeout: float | None = None) -> JobRecord | None:
        with self._lock:
            item = self._jobs.get(job_id)
        if item is None:
            return None
        item.done_event.wait(timeout=timeout)
        return item.record

    def cancel_all(self, *, kill_timeout_sec: float = 1.0) -> None:
        running: list[tuple[str, _QueuedJob, Callable[[], None] | None]] = []
        newly_cancelled: list[JobRecord] = []
        now = time.monotonic()
        with self._lock:
            for jid, item in self._jobs.items():
                if item.record.state in (JobState.COMPLETED, JobState.CANCELLED, JobState.FAILED):
                    continue
                item.cancel_event.set()
                if item.record.state == JobState.RUNNING:
                    running.append((jid, item, item.on_force_cancel))
                else:
                    item.record.state = JobState.CANCELLED
                    item.record.finished_at = now
                    item.fn = None
                    item.on_force_cancel = None
                    item.done_event.set()
                    newly_cancelled.append(item.record)
        for rec in newly_cancelled:
            self._notify(rec)
        for jid, item, force_cb in running:
            if not item.done_event.wait(timeout=kill_timeout_sec):
                if force_cb is not None:
                    try:
                        force_cb()
                    except Exception:
                        logger.exception("Force-cancel hook failed for job %s", jid)
                item.done_event.wait(timeout=2.0)

    def _prune_history_locked(self) -> None:
        if len(self._jobs) <= _MAX_JOB_HISTORY:
            return
        overflow = len(self._jobs) - _MAX_JOB_HISTORY
        for jid in list(self._jobs.keys()):
            if overflow <= 0:
                break
            rec = self._jobs[jid].record
            if rec.state in (JobState.COMPLETED, JobState.CANCELLED, JobState.FAILED):
                self._jobs.pop(jid, None)
                overflow -= 1

    def shutdown(self) -> None:
        """Cancel all jobs and stop the background runner thread cleanly."""
        self.cancel_all(kill_timeout_sec=0.5)
        self._stop = True
        self._queue.put(None)
        self._worker.join(timeout=3.0)

    def _notify(self, record: JobRecord) -> None:
        if self._on_update is not None:
            try:
                self._on_update(record)
            except Exception:
                logger.exception("Job update listener failed for %s", record.job_id)

    def _run_loop(self) -> None:
        while not self._stop:
            item = self._queue.get()
            if item is None:
                break
            rec = item.record
            with self._lock:
                if item.cancel_event.is_set() or rec.state == JobState.CANCELLED:
                    already_done = rec.state == JobState.CANCELLED
                    rec.state = JobState.CANCELLED
                    rec.finished_at = time.monotonic()
                    item.fn = None
                    item.on_force_cancel = None
                    self._prune_history_locked()
                    item.done_event.set()
                    skip = True
                else:
                    fn = item.fn
                    rec.state = JobState.RUNNING
                    rec.started_at = time.monotonic()
                    skip = False
                    already_done = False
            if skip:
                if not already_done:
                    self._notify(rec)
                continue

            self._notify(rec)

            def _on_progress(prog: JobProgress, r: JobRecord = rec) -> None:
                r.progress = prog
                self._notify(r)

            ctx = JobContext(rec.job_id, item.cancel_event, _on_progress)
            try:
                if fn is not None:
                    with self._sleep:
                        fn(ctx)
            except CancelledError:
                with self._lock:
                    rec.state = JobState.CANCELLED
            except Exception as exc:
                with self._lock:
                    rec.state = JobState.FAILED
                    rec.error = exception_to_vmt_error(exc)
                logger.exception("Job %s (%s) failed", rec.job_id, rec.name)
            else:
                with self._lock:
                    rec.state = (
                        JobState.CANCELLED if item.cancel_event.is_set() else JobState.COMPLETED
                    )
            finally:
                with self._lock:
                    rec.finished_at = time.monotonic()
                    item.fn = None
                    item.on_force_cancel = None
                    self._prune_history_locked()
                self._notify(rec)
                item.done_event.set()

    def __enter__(self) -> JobManager:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown()


class ThermalSlowdownMonitor:
    """Detect sustained GPU per-frame slowdown during long jobs (M5-10, R-12)."""

    def __init__(
        self,
        *,
        warmup_frames: int = 2,
        baseline_window: int = 6,
        rolling_window: int = 5,
        slowdown_ratio: float = 1.35,
        min_baseline_s: float = 0.05,
    ) -> None:
        self._warmup_frames = max(0, warmup_frames)
        self._baseline_window = max(1, baseline_window)
        self._rolling_window = max(1, rolling_window)
        self._slowdown_ratio = slowdown_ratio
        self._min_baseline_s = min_baseline_s
        self._count: int = 0
        self._baseline_samples: list[float] = []
        self._baseline_s: float | None = None
        self._recent: deque[float] = deque(maxlen=self._rolling_window)
        self.slowdown_detected: bool = False

    def reset(self) -> None:
        self._count = 0
        self._baseline_samples.clear()
        self._baseline_s = None
        self._recent.clear()
        self.slowdown_detected = False

    @property
    def baseline_s(self) -> float | None:
        return self._baseline_s

    def record_frame(self, sec_per_frame: float) -> tuple[float, bool]:
        """Record one frame duration (s) and return ``(rolling_s_per_frame, slowdown_detected)``."""
        spf = max(0.0, float(sec_per_frame))
        self._count += 1
        self._recent.append(spf)
        rolling = float(statistics.median(self._recent))

        if self._count > self._warmup_frames and self._baseline_s is None:
            self._baseline_samples.append(spf)
            if len(self._baseline_samples) >= self._baseline_window:
                self._baseline_s = float(statistics.median(self._baseline_samples))

        if (
            self._baseline_s is not None
            and self._baseline_s >= self._min_baseline_s
            and len(self._recent) >= self._rolling_window
        ):
            self.slowdown_detected = rolling >= (self._baseline_s * self._slowdown_ratio)
        else:
            self.slowdown_detected = False

        return rolling, self.slowdown_detected
