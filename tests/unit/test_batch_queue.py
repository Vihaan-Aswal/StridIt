"""Unit tests for v0.4 persistent batch queue (store, crash recovery, runner)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from stridit.core.identity import DATA_DIR_ENV_VAR
from stridit.core.paths import get_batch_queue_path
from stridit.pipeline.batch_queue import (
    BatchJob,
    BatchQueueRunner,
    BatchQueueStore,
)


def _job(tmp_path: Path, label: str = "job", **overrides: Any) -> BatchJob:
    project = tmp_path / f"{label}.vmt.json"
    project.write_text("{}", encoding="utf-8")
    kwargs: dict[str, Any] = {
        "project_path": str(project),
        "label": label,
        "preset_id": "prores422hq_gray",
        "output_dir": str(tmp_path / "out"),
    }
    kwargs.update(overrides)
    return BatchJob(**kwargs)


def _store(tmp_path: Path) -> tuple[BatchQueueStore, Path]:
    path = tmp_path / "batch_queue.json"
    return BatchQueueStore(path), path


def test_round_trip_unicode_spaced_path_and_defaults(tmp_path: Path) -> None:
    unicode_dir = tmp_path / "projekty zażółć"
    unicode_dir.mkdir(parents=True)
    project = unicode_dir / "zażółć gęślą jaźń.vmt.json"
    project.write_text("{}", encoding="utf-8")
    job = BatchJob(
        project_path=str(project),
        label="zażółć gęślą jaźń — 子",
        preset_id="exr_rgba_sequence",
        output_dir=str(tmp_path / "wydzielone wyjście"),
        alpha_mode="straight",
        defringe_enabled=True,
        mode="matte",
        progress=0.25,
        output_paths=["D:/out/frame_000001.exr"],
    )

    # to_dict/from_dict round-trip preserves every field.
    clone = BatchJob.from_dict(job.to_dict())
    assert clone == job

    store, path = _store(tmp_path)
    store.add_job(job)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == 1
    assert raw["jobs"][0]["label"] == job.label

    reloaded = BatchQueueStore(path)
    loaded = reloaded.get_job(job.job_id)
    assert loaded is not None
    assert loaded.project_path == job.project_path
    assert loaded.preset_id == "exr_rgba_sequence"
    assert loaded.alpha_mode == "straight"
    assert loaded.defringe_enabled is True
    assert loaded.mode == "matte"
    assert loaded.progress == 0.25
    assert loaded.output_paths == ["D:/out/frame_000001.exr"]
    assert loaded.created_at == job.created_at
    assert loaded.started_at is None and loaded.finished_at is None

    # Minimal dict -> defaults; unknown keys ignored.
    minimal = BatchJob.from_dict(
        {
            "project_path": str(project),
            "preset_id": "png16_sequence",
            "output_dir": str(tmp_path / "o"),
            "unknown_future_key": {"anything": 1},
            "schema_version": 99,
        }
    )
    assert minimal.label == project.stem
    assert minimal.status == "pending"
    assert minimal.progress == 0.0
    assert minimal.alpha_mode == "premultiplied"
    assert minimal.defringe_enabled is False
    assert minimal.mode == "matte"
    assert minimal.output_paths == []
    assert minimal.job_id


def test_batch_job_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="preset_id"):
        _job(tmp_path, "badpreset", preset_id="not_a_preset")
    with pytest.raises(ValueError, match="alpha_mode"):
        _job(tmp_path, "badalpha", alpha_mode="bogus")
    with pytest.raises(ValueError, match="progress"):
        _job(tmp_path, "badprog", progress=1.5)
    with pytest.raises(ValueError, match="project_path"):
        BatchJob(
            project_path="",
            label="x",
            preset_id="prores422hq_gray",
            output_dir=str(tmp_path / "o"),
        )


def test_crash_recovery_running_becomes_failed_and_persists(tmp_path: Path) -> None:
    store, path = _store(tmp_path)
    job = _job(tmp_path, "crashy")
    store.add_job(job)
    store.mark_running(job.job_id)
    del store  # abandon a "running" job on disk

    recovered = BatchQueueStore(path)
    loaded = recovered.get_job(job.job_id)
    assert loaded is not None
    assert loaded.status == "failed"
    assert loaded.error_message == "Interrupted by previous session shutdown"
    assert loaded.finished_at is not None
    assert loaded.started_at is not None

    again = BatchQueueStore(path)
    reloaded = again.get_job(job.job_id)
    assert reloaded is not None
    assert reloaded.status == "failed"
    assert reloaded.error_message == "Interrupted by previous session shutdown"
    assert reloaded.finished_at == loaded.finished_at


def test_store_mutations_move_remove_retry_clear(tmp_path: Path) -> None:
    store, _path = _store(tmp_path)
    a = store.add_job(_job(tmp_path, "a"))
    b = store.add_job(_job(tmp_path, "b"))
    c = store.add_job(_job(tmp_path, "c"))
    with pytest.raises(ValueError, match="Duplicate"):
        store.add_job(_job(tmp_path, "dup", job_id=a.job_id))
    assert store.get_job("missing-id") is None
    assert [j.job_id for j in store.list_jobs()] == [a.job_id, b.job_id, c.job_id]

    store.move_job(c.job_id, 0)
    assert [j.job_id for j in store.list_jobs()] == [c.job_id, a.job_id, b.job_id]
    store.move_job(c.job_id, 99)  # clamped to end
    assert [j.job_id for j in store.list_jobs()] == [a.job_id, b.job_id, c.job_id]

    store.mark_running(a.job_id)
    with pytest.raises(ValueError, match="pending"):
        store.move_job(a.job_id, 0)
    with pytest.raises(ValueError, match="running"):
        store.remove_job(a.job_id)
    assert store.remove_job("missing-id") is False
    assert store.remove_job(c.job_id) is True

    store.mark_failed(a.job_id, "boom")
    retried = store.retry_job(a.job_id)
    assert retried.status == "pending"
    assert retried.error_message == "" and retried.progress == 0.0
    assert retried.started_at is None and retried.finished_at is None
    assert retried.output_paths == []

    store.mark_completed(b.job_id, ["D:/out/b.mov"])
    with pytest.raises(ValueError, match="failed/cancelled"):
        store.retry_job(b.job_id)

    store.mark_running(a.job_id)
    d = store.add_job(_job(tmp_path, "d"))
    store.mark_failed(d.job_id, "bad")
    e = store.add_job(_job(tmp_path, "e"))
    store.mark_cancelled(e.job_id)
    removed = store.clear_finished()
    assert removed == 3  # b completed, d failed, e cancelled
    assert [j.job_id for j in store.list_jobs()] == [a.job_id]  # running kept
    a_now = store.get_job(a.job_id)
    assert a_now is not None and a_now.status == "running"


class _RecordingExecutor:
    def __init__(self, fail_label: str | None = None) -> None:
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0
        self.fail_label = fail_label
        self.on_second_disk_check: Any = None

    def __call__(self, job: BatchJob, cancel_event: threading.Event, on_progress: Any) -> list[str]:
        self.calls.append(job.label)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.fail_label == job.label:
                raise RuntimeError(f"boom-{job.label}")
            on_progress(0.5, "half")
            if self.on_second_disk_check is not None and job.label == "job2":
                self.on_second_disk_check()
            return [f"D:/out/{job.label}.mov"]
        finally:
            self.active -= 1


def test_runner_sequential_persist_per_transition(tmp_path: Path) -> None:
    store, path = _store(tmp_path)
    jobs = [store.add_job(_job(tmp_path, f"job{i}")) for i in (1, 2, 3)]
    executor = _RecordingExecutor()
    transitions: list[tuple[str, str]] = []
    finished_calls: list[list[str]] = []

    def _check_job1_completed_on_disk() -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        by_id = {j["job_id"]: j for j in raw["jobs"]}
        assert by_id[jobs[0].job_id]["status"] == "completed"

    executor.on_second_disk_check = _check_job1_completed_on_disk
    runner = BatchQueueRunner(
        store,
        executor,
        on_job_updated=lambda j: transitions.append((j.label, j.status)),
        on_queue_finished=lambda js: finished_calls.append([j.status for j in js]),
    )
    runner.run()

    assert executor.calls == ["job1", "job2", "job3"]
    assert executor.max_active == 1
    for job in jobs:
        loaded = store.get_job(job.job_id)
        assert loaded is not None
        assert loaded.status == "completed"
        assert loaded.output_paths == [f"D:/out/{job.label}.mov"]
        assert loaded.progress == 1.0
        assert loaded.started_at is not None and loaded.finished_at is not None
    assert ("job1", "running") in transitions and ("job1", "completed") in transitions
    assert finished_calls == [["completed", "completed", "completed"]]


def test_runner_continue_on_error_and_missing_project(tmp_path: Path) -> None:
    store, _path = _store(tmp_path)
    j1 = store.add_job(_job(tmp_path, "job1"))
    j2 = store.add_job(_job(tmp_path, "job2"))
    j3 = store.add_job(_job(tmp_path, "job3"))
    executor = _RecordingExecutor(fail_label="job2")
    BatchQueueRunner(store, executor).run()
    assert executor.calls == ["job1", "job2", "job3"]
    s1 = store.get_job(j1.job_id)
    s2 = store.get_job(j2.job_id)
    s3 = store.get_job(j3.job_id)
    assert s1 is not None and s1.status == "completed"
    assert s2 is not None and s2.status == "failed" and "boom-job2" in s2.error_message
    assert s3 is not None and s3.status == "completed"

    missing_store, _ = _store(tmp_path / "second")
    ghost = BatchJob(
        project_path=str(tmp_path / "does_not_exist.vmt.json"),
        label="ghost",
        preset_id="prores422hq_gray",
        output_dir=str(tmp_path / "out"),
    )
    real = _job(tmp_path, "real")
    missing_store.add_job(ghost)
    missing_store.add_job(real)
    executor2 = _RecordingExecutor()
    BatchQueueRunner(missing_store, executor2).run()
    assert executor2.calls == ["real"]
    g = missing_store.get_job(ghost.job_id)
    r = missing_store.get_job(real.job_id)
    assert g is not None and g.status == "failed"
    assert g.error_message.startswith("Project file not found:")
    assert r is not None and r.status == "completed"


def test_runner_cancel_all_stops_after_current(tmp_path: Path) -> None:
    store, _path = _store(tmp_path)
    j1 = store.add_job(_job(tmp_path, "job1"))
    j2 = store.add_job(_job(tmp_path, "job2"))
    calls: list[str] = []
    finished: list[list[str]] = []
    runner_holder: dict[str, BatchQueueRunner] = {}

    def executor(job: BatchJob, cancel_event: threading.Event, on_progress: Any) -> list[str]:
        calls.append(job.label)
        runner_holder["runner"].cancel_all()
        deadline = time.monotonic() + 5.0
        while not cancel_event.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        return []

    runner = BatchQueueRunner(
        store,
        executor,
        on_queue_finished=lambda js: finished.append([j.status for j in js]),
    )
    runner_holder["runner"] = runner
    runner.run()

    assert calls == ["job1"]
    s1 = store.get_job(j1.job_id)
    s2 = store.get_job(j2.job_id)
    assert s1 is not None and s1.status == "cancelled"
    assert s2 is not None and s2.status == "pending"
    assert finished == [["cancelled", "pending"]]


def test_runner_cancel_current_continues_to_next(tmp_path: Path) -> None:
    store, _path = _store(tmp_path)
    j1 = store.add_job(_job(tmp_path, "job1"))
    j2 = store.add_job(_job(tmp_path, "job2"))
    calls: list[str] = []
    runner_holder: dict[str, BatchQueueRunner] = {}

    def executor(job: BatchJob, cancel_event: threading.Event, on_progress: Any) -> list[str]:
        calls.append(job.label)
        if job.label == "job1":
            runner_holder["runner"].cancel_current()
            deadline = time.monotonic() + 5.0
            while not cancel_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.01)
            return []
        return [f"D:/out/{job.label}.mov"]

    runner = BatchQueueRunner(store, executor)
    runner_holder["runner"] = runner
    runner.run()

    assert calls == ["job1", "job2"]
    s1 = store.get_job(j1.job_id)
    s2 = store.get_job(j2.job_id)
    assert s1 is not None and s1.status == "cancelled"
    assert s2 is not None and s2.status == "completed"


def test_default_path_uses_stridit_data_dir_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(data_dir))
    assert get_batch_queue_path() == data_dir / "batch_queue.json"
    job = _job(tmp_path, "defaulted")
    store = BatchQueueStore()
    store.add_job(job)
    assert (data_dir / "batch_queue.json").is_file()
    loaded = BatchQueueStore().get_job(job.job_id)
    assert loaded is not None and loaded.label == "defaulted"
