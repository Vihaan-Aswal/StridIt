"""Persistent batch export queue: job records, atomic JSON store, sequential runner (v0.4).

Pure-Python queue model with zero PySide6/torch/worker imports so it can be
unit-tested headlessly and driven by any executor implementation. Persistence
reuses ``stridit.core.atomic.atomic_write_json`` (same-dir ``.partial`` + fsync +
``os.replace`` with retry). All store mutations are thread-safe (``RLock``)
and persisted atomically before returning.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from stridit.core.atomic import atomic_write_json
from stridit.core.config import VALID_MATTE_PRESETS
from stridit.core.ipc_schemas import parse_obj_ids
from stridit.core.paths import get_batch_queue_path

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
INTERRUPTED_ERROR = "Interrupted by previous session shutdown"

BatchJobStatus = Literal["pending", "running", "completed", "failed", "cancelled"]
BatchJobMode = Literal["matte", "composite", "alpha_video"]
BatchAlphaMode = Literal["straight", "premultiplied"]
BatchMode = Literal["matte_and_export", "export_only"]
BatchLayerScope = Literal["active", "combined", "separate"]

_VALID_STATUSES = frozenset({"pending", "running", "completed", "failed", "cancelled"})
_VALID_MODES = frozenset({"matte", "composite", "alpha_video"})
_VALID_ALPHA_MODES = frozenset({"straight", "premultiplied"})
_VALID_BATCH_MODES = frozenset({"matte_and_export", "export_only"})
_VALID_LAYER_SCOPES = frozenset({"active", "combined", "separate"})


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class BatchJob:
    """One queued export job (project file + export settings + run state)."""

    project_path: str
    label: str
    preset_id: str
    output_dir: str
    alpha_mode: BatchAlphaMode = "premultiplied"
    defringe_enabled: bool = False
    mode: BatchJobMode = "matte"
    batch_mode: BatchMode = "matte_and_export"
    layer_scope: BatchLayerScope = "active"
    target_obj_ids: tuple[int, ...] = ()
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    status: BatchJobStatus = "pending"
    progress: float = 0.0
    error_message: str = ""
    output_paths: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=_utcnow_iso)
    started_at: str | None = None
    finished_at: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("project_path", self.project_path),
            ("label", self.label),
            ("preset_id", self.preset_id),
            ("output_dir", self.output_dir),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"BatchJob.{name} must be a non-empty string")
        if self.preset_id not in VALID_MATTE_PRESETS:
            raise ValueError(
                f"BatchJob.preset_id must be one of {sorted(VALID_MATTE_PRESETS)}, "
                f"got {self.preset_id!r}"
            )
        if self.alpha_mode not in _VALID_ALPHA_MODES:
            raise ValueError(f"BatchJob.alpha_mode is invalid: {self.alpha_mode!r}")
        if self.mode not in _VALID_MODES:
            raise ValueError(f"BatchJob.mode is invalid: {self.mode!r}")
        if self.batch_mode not in _VALID_BATCH_MODES:
            raise ValueError(f"BatchJob.batch_mode is invalid: {self.batch_mode!r}")
        if self.layer_scope not in _VALID_LAYER_SCOPES:
            raise ValueError(f"BatchJob.layer_scope is invalid: {self.layer_scope!r}")
        cleaned_ids: list[int] = []
        for oid in self.target_obj_ids:
            if not isinstance(oid, int) or isinstance(oid, bool) or oid < 1:
                raise ValueError(f"BatchJob.target_obj_ids entries must be >= 1, got {oid!r}")
            if oid not in cleaned_ids:
                cleaned_ids.append(oid)
        self.target_obj_ids = tuple(cleaned_ids)
        if self.status not in _VALID_STATUSES:
            raise ValueError(f"BatchJob.status is invalid: {self.status!r}")
        # Choice: raise on out-of-range progress (data integrity) rather than
        # silently clamping direct construction; the runner/store clamp inputs.
        if not (0.0 <= float(self.progress) <= 1.0):
            raise ValueError(f"BatchJob.progress must be within [0.0, 1.0], got {self.progress!r}")
        self.progress = float(self.progress)
        self.output_paths = [str(p) for p in self.output_paths]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            **dataclasses.asdict(self),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchJob:
        """Build a job from a persisted dict, leniently.

        Missing fields fall back to defaults (label defaults to the project
        file stem); unknown keys are ignored; ``schema_version`` is accepted
        leniently at any value (forward-compatible reads). Progress is
        clamped into ``[0, 1]`` here (direct construction raises instead).
        """
        project_path = str(data.get("project_path") or "")
        raw_progress = data.get("progress", 0.0)
        try:
            progress = float(raw_progress)
        except (TypeError, ValueError):
            progress = 0.0
        progress = min(1.0, max(0.0, progress))
        raw_outputs = data.get("output_paths") or []
        output_paths = [str(p) for p in raw_outputs] if isinstance(raw_outputs, Iterable) else []
        return cls(
            project_path=project_path,
            label=str(data.get("label") or Path(project_path).stem or "batch-job"),
            preset_id=str(data.get("preset_id") or "prores422hq_gray"),
            output_dir=str(data.get("output_dir") or ""),
            alpha_mode=cast_alpha_mode(data.get("alpha_mode")),
            defringe_enabled=bool(data.get("defringe_enabled", False)),
            mode=cast_mode(data.get("mode")),
            batch_mode=cast_batch_mode(data.get("batch_mode")),
            layer_scope=cast_layer_scope(data.get("layer_scope")),
            target_obj_ids=parse_target_obj_ids(data.get("target_obj_ids")),
            job_id=str(data.get("job_id") or uuid.uuid4().hex),
            status=cast_status(data.get("status")),
            progress=progress,
            error_message=str(data.get("error_message") or ""),
            output_paths=output_paths,
            created_at=str(data.get("created_at") or _utcnow_iso()),
            started_at=_opt_str(data.get("started_at")),
            finished_at=_opt_str(data.get("finished_at")),
        )


def _opt_str(value: Any) -> str | None:
    return str(value) if isinstance(value, str) and value else None


def cast_alpha_mode(value: Any) -> BatchAlphaMode:
    return "straight" if value == "straight" else "premultiplied"


def cast_mode(value: Any) -> BatchJobMode:
    return value if value in _VALID_MODES else "matte"


def cast_status(value: Any) -> BatchJobStatus:
    return value if value in _VALID_STATUSES else "pending"


def cast_batch_mode(value: Any) -> BatchMode:
    return value if value in _VALID_BATCH_MODES else "matte_and_export"


def cast_layer_scope(value: Any) -> BatchLayerScope:
    """Lenient layer_scope parse for persisted v1 jobs (missing -> ``"active"``)."""
    return value if value in _VALID_LAYER_SCOPES else "active"


def parse_target_obj_ids(value: Any) -> tuple[int, ...]:
    """Lenient target_obj_ids parse: deduped ints >= 1, anything else -> ``()``."""
    return parse_obj_ids(value)


class BatchQueueStore:
    """Thread-safe JSON-backed batch job store with crash recovery.

    Corrupt JSON on load raises (never silently wipes the queue). Jobs found
    in ``running`` state at load are recovered to ``failed`` with the exact
    message ``Interrupted by previous session shutdown`` and persisted.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = Path(path) if path is not None else get_batch_queue_path()
        self._lock = threading.RLock()
        self._jobs: list[BatchJob] = []
        self._last_progress_saved: dict[str, tuple[float, float]] = {}
        with self._lock:
            self._load_locked()

    @property
    def path(self) -> Path:
        return self._path

    def load(self) -> None:
        with self._lock:
            self._load_locked()

    def reload(self) -> None:
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        if not self._path.is_file():
            self._jobs = []
            return
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("jobs"), list):
            raise ValueError(f"Batch queue file is malformed: {self._path}")
        jobs: list[BatchJob] = []
        for entry in raw["jobs"]:
            if not isinstance(entry, dict):
                raise ValueError(f"Batch queue job entry is not an object: {entry!r}")
            jobs.append(BatchJob.from_dict(entry))
        changed = False
        for job in jobs:
            if job.status == "running":
                job.status = "failed"
                job.error_message = INTERRUPTED_ERROR
                if job.finished_at is None:
                    job.finished_at = _utcnow_iso()
                changed = True
        self._jobs = jobs
        if changed:
            self._save_locked()

    def _save_locked(self) -> None:
        atomic_write_json(
            self._path,
            {"schema_version": SCHEMA_VERSION, "jobs": [job.to_dict() for job in self._jobs]},
        )

    @staticmethod
    def _copy(job: BatchJob) -> BatchJob:
        return dataclasses.replace(job, output_paths=list(job.output_paths))

    def _get_locked(self, job_id: str) -> BatchJob | None:
        for job in self._jobs:
            if job.job_id == job_id:
                return job
        return None

    def _require_locked(self, job_id: str) -> BatchJob:
        job = self._get_locked(job_id)
        if job is None:
            raise KeyError(f"Unknown batch job id: {job_id!r}")
        return job

    def add_job(self, job: BatchJob) -> BatchJob:
        with self._lock:
            if self._get_locked(job.job_id) is not None:
                raise ValueError(f"Duplicate batch job id: {job.job_id!r}")
            stored = self._copy(job)
            self._jobs.append(stored)
            self._save_locked()
            return self._copy(stored)

    def get_job(self, job_id: str) -> BatchJob | None:
        with self._lock:
            job = self._get_locked(job_id)
            return self._copy(job) if job is not None else None

    def list_jobs(self) -> list[BatchJob]:
        with self._lock:
            return [self._copy(job) for job in self._jobs]

    def remove_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._get_locked(job_id)
            if job is None:
                return False
            if job.status == "running":
                raise ValueError(f"Cannot remove running batch job: {job_id!r}")
            self._jobs.remove(job)
            self._save_locked()
            return True

    def move_job(self, job_id: str, new_index: int) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            if job.status != "pending":
                raise ValueError(
                    f"Only pending jobs can be moved (job {job_id!r} is {job.status!r})"
                )
            self._jobs.remove(job)
            clamped = max(0, min(len(self._jobs), int(new_index)))
            self._jobs.insert(clamped, job)
            self._save_locked()
            return self._copy(job)

    def retry_job(self, job_id: str) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            if job.status not in ("failed", "cancelled"):
                raise ValueError(
                    f"Only failed/cancelled jobs can be retried (job {job_id!r} is {job.status!r})"
                )
            job.status = "pending"
            job.error_message = ""
            job.progress = 0.0
            job.started_at = None
            job.finished_at = None
            job.output_paths = []
            self._save_locked()
            return self._copy(job)

    def clear_finished(self) -> int:
        with self._lock:
            before = len(self._jobs)
            self._jobs = [j for j in self._jobs if j.status in ("pending", "running")]
            removed = before - len(self._jobs)
            if removed:
                self._save_locked()
            return removed

    def mark_running(self, job_id: str) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            job.status = "running"
            job.started_at = _utcnow_iso()
            job.finished_at = None
            job.error_message = ""
            self._save_locked()
            return self._copy(job)

    def update_progress(self, job_id: str, progress: float) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            clamped = min(1.0, max(0.0, float(progress)))
            job.progress = clamped
            now = time.monotonic()
            prev = self._last_progress_saved.get(job_id)
            if (
                prev is None
                or clamped in (0.0, 1.0)
                or abs(clamped - prev[0]) >= 0.05
                or (now - prev[1]) >= 1.0
            ):
                self._save_locked()
                self._last_progress_saved[job_id] = (clamped, now)
            return self._copy(job)

    def mark_completed(self, job_id: str, output_paths: Iterable[str]) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            job.status = "completed"
            job.progress = 1.0
            job.finished_at = _utcnow_iso()
            job.output_paths = [str(p) for p in output_paths]
            self._save_locked()
            return self._copy(job)

    def mark_failed(self, job_id: str, error_message: str) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            job.status = "failed"
            job.error_message = str(error_message)
            job.finished_at = _utcnow_iso()
            self._save_locked()
            return self._copy(job)

    def mark_cancelled(self, job_id: str) -> BatchJob:
        with self._lock:
            job = self._require_locked(job_id)
            job.status = "cancelled"
            job.finished_at = _utcnow_iso()
            self._save_locked()
            return self._copy(job)


ProgressCallback = Callable[[float, str], None]
BatchExecutor = Callable[[BatchJob, threading.Event, ProgressCallback], list[str]]
JobUpdatedCallback = Callable[[BatchJob], None]
QueueFinishedCallback = Callable[[list[BatchJob]], None]


class BatchQueueRunner:
    """Sequential runner over a :class:`BatchQueueStore` with an injected executor.

    The executor receives a fresh copy of the running job, a per-job cancel
    event, and an ``on_progress(pct, message="")`` callback (clamped/saved/
    notified). ``cancel_current()`` sets only the current job's event;
    ``cancel_all()`` additionally stops the loop after the current job.
    Callback exceptions are logged and swallowed.
    """

    def __init__(
        self,
        store: BatchQueueStore,
        executor: BatchExecutor,
        on_job_updated: JobUpdatedCallback | None = None,
        on_queue_finished: QueueFinishedCallback | None = None,
    ) -> None:
        self._store = store
        self._executor = executor
        self._on_job_updated = on_job_updated
        self._on_queue_finished = on_queue_finished
        self._run_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._current_lock = threading.Lock()
        self._current_event: threading.Event | None = None

    def _notify(self, job: BatchJob) -> None:
        if self._on_job_updated is None:
            return
        try:
            self._on_job_updated(job)
        except Exception:
            logger.exception("BatchQueueRunner on_job_updated callback raised")

    def run(self) -> None:
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("BatchQueueRunner.run() is already in progress")
        try:
            self._stop_event.clear()
            while not self._stop_event.is_set():
                pending = [j for j in self._store.list_jobs() if j.status == "pending"]
                if not pending:
                    break
                self._run_one(pending[0])
        finally:
            self._run_lock.release()
            if self._on_queue_finished is not None:
                try:
                    self._on_queue_finished(self._store.list_jobs())
                except Exception:
                    logger.exception("BatchQueueRunner on_queue_finished callback raised")

    def cancel_current(self) -> None:
        with self._current_lock:
            event = self._current_event
        if event is not None:
            event.set()

    def cancel_all(self) -> None:
        self._stop_event.set()
        self.cancel_current()

    def _run_one(self, job: BatchJob) -> None:
        if not Path(job.project_path).is_file():
            updated = self._store.mark_failed(
                job.job_id, f"Project file not found: {job.project_path}"
            )
            self._notify(updated)
            return

        running = self._store.mark_running(job.job_id)
        self._notify(running)
        cancel_event = threading.Event()
        with self._current_lock:
            self._current_event = cancel_event

        def on_progress(pct: float, message: str = "") -> None:
            if message:
                logger.debug("batch job %s progress: %s", job.job_id, message)
            self._notify(self._store.update_progress(job.job_id, pct))

        try:
            current = self._store.get_job(job.job_id) or running
            outputs = self._executor(current, cancel_event, on_progress)
            if cancel_event.is_set() or self._stop_event.is_set():
                updated = self._store.mark_cancelled(job.job_id)
            else:
                updated = self._store.mark_completed(job.job_id, list(outputs))
        except Exception as exc:
            if cancel_event.is_set() or self._stop_event.is_set():
                updated = self._store.mark_cancelled(job.job_id)
            else:
                updated = self._store.mark_failed(job.job_id, str(exc) or repr(exc))
        finally:
            with self._current_lock:
                if self._current_event is cancel_event:
                    self._current_event = None
        self._notify(updated)
