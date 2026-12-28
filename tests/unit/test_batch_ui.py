"""Unit tests for v0.4 BatchController (Qt state machine, fake phase starters)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from stridit.app.controllers.batch_controller import BatchController
from stridit.pipeline.batch_queue import BatchJob, BatchJobMode, BatchMode, BatchQueueStore


def _ensure_app() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        QApplication([])


def _pump_until(predicate: Any, timeout_s: float = 15.0) -> bool:
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    assert app is not None
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def _fake_win(*, busy: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        job_state=SimpleNamespace(is_busy=busy),
        _show_error_dialogs=True,
        current_source_info={"path": "D:/clip.mp4", "frame_count": 48},
        _mask_store=object(),
        _pending_project=None,
        last_error_message="",
    )


def _job(
    tmp_path: Path,
    label: str,
    mode: BatchJobMode = "matte",
    preset: str = "prores422hq_gray",
    batch_mode: BatchMode = "matte_and_export",
) -> BatchJob:
    project = tmp_path / f"{label}.vmt.json"
    project.write_text("{}", encoding="utf-8")
    return BatchJob(
        project_path=str(project),
        label=label,
        preset_id=preset,
        output_dir=str(tmp_path / "out"),
        mode=mode,
        batch_mode=batch_mode,
    )


def _schedule(ctrl: BatchController, fn: Any) -> None:
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, fn)


def test_batch_controller_sequential_matte_export_fail_export(tmp_path: Path) -> None:
    _ensure_app()
    store = BatchQueueStore(tmp_path / "q.json")
    j1 = store.add_job(_job(tmp_path, "job1", mode="matte"))
    j2 = store.add_job(_job(tmp_path, "job2", mode="composite"))
    j3 = store.add_job(_job(tmp_path, "job3", mode="composite"))
    win = _fake_win()
    ctrl = BatchController(win=win, store=store)  # type: ignore[arg-type]

    transitions: list[tuple[str, str]] = []
    finished: list[bool] = []
    ctrl.job_updated.connect(lambda jid: transitions.append((jid, store.get_job(jid).status)))  # type: ignore[union-attr]
    ctrl.batch_state_changed.connect(finished.append)

    load_calls: list[str] = []
    matte_runs: list[str] = []
    export_jobs: list[str] = []

    def fake_load(job: BatchJob) -> bool:
        load_calls.append(job.label)
        _schedule(ctrl, lambda: ctrl._on_clip_opened({"path": job.project_path}))
        return True

    def fake_matting(job: BatchJob) -> bool:
        matte_runs.append(job.label)
        win._active_matte_run_id = 7
        _schedule(ctrl, lambda: ctrl._on_matte_progress(7, 1, 2, "50%"))
        _schedule(ctrl, lambda: ctrl._on_matte_done(7, 48, False))
        return True

    def fake_export(job: BatchJob) -> bool:
        export_jobs.append(job.label)
        if job.label == "job2":
            _schedule(ctrl, lambda: ctrl._on_export_failed("Export Failed", "boom"))
        else:
            out = str(tmp_path / f"{job.label}.mov")
            _schedule(ctrl, lambda: ctrl._on_export_progress(1, 2, "50%"))
            _schedule(ctrl, lambda: ctrl._on_export_done(out))
        return True

    ctrl._start_load = fake_load  # type: ignore[method-assign]
    ctrl._start_matting = fake_matting  # type: ignore[method-assign]
    ctrl._start_export = fake_export  # type: ignore[method-assign]

    assert ctrl.start_queue() is True
    assert _pump_until(lambda: finished == [True, False], timeout_s=20.0)

    assert load_calls == ["job1", "job2", "job3"]
    assert matte_runs == ["job1"]  # export-only jobs skip matting
    assert export_jobs == ["job1", "job2", "job3"]

    reloaded = BatchQueueStore(tmp_path / "q.json")
    s1 = reloaded.get_job(j1.job_id)
    s2 = reloaded.get_job(j2.job_id)
    s3 = reloaded.get_job(j3.job_id)
    assert s1 is not None and s1.status == "completed"
    assert s1.output_paths == [str(tmp_path / "job1.mov")]
    assert s1.progress == 1.0 and s1.started_at and s1.finished_at
    assert s2 is not None and s2.status == "failed" and "boom" in s2.error_message
    assert s3 is not None and s3.status == "completed"
    assert (j1.job_id, "running") in transitions
    assert (j1.job_id, "completed") in transitions
    assert finished == [True, False]
    assert win._show_error_dialogs is True  # restored after queue finish


def test_batch_controller_cancel_all_mid_matte(tmp_path: Path) -> None:
    _ensure_app()
    store = BatchQueueStore(tmp_path / "q.json")
    j1 = store.add_job(_job(tmp_path, "job1", mode="matte"))
    j2 = store.add_job(_job(tmp_path, "job2", mode="composite"))
    win = _fake_win()
    ctrl = BatchController(win=win, store=store)  # type: ignore[arg-type]
    finished: list[bool] = []
    ctrl.batch_state_changed.connect(finished.append)
    cancel_calls: list[int] = []

    def fake_load(job: BatchJob) -> bool:
        _schedule(ctrl, lambda: ctrl._on_clip_opened({"path": job.project_path}))
        return True

    def fake_matting(job: BatchJob) -> bool:
        win._active_matte_run_id = 3
        return True  # hangs in MATTING phase until test drives completion

    ctrl._start_load = fake_load  # type: ignore[method-assign]
    ctrl._start_matting = fake_matting  # type: ignore[method-assign]
    ctrl._cancel_active = lambda: cancel_calls.append(1)  # type: ignore[method-assign]

    assert ctrl.start_queue() is True
    assert _pump_until(lambda: ctrl.phase == "matting", timeout_s=10.0)
    ctrl.cancel_all()
    assert cancel_calls == [1]
    assert win._show_error_dialogs is False  # still suppressed mid-run

    _schedule(ctrl, lambda: ctrl._on_matte_done(3, 0, True))
    assert _pump_until(lambda: finished == [True, False], timeout_s=10.0)

    s1 = store.get_job(j1.job_id)
    s2 = store.get_job(j2.job_id)
    assert s1 is not None and s1.status == "cancelled"
    assert s2 is not None and s2.status == "pending"
    assert str(ctrl.phase) == "idle"
    assert win._show_error_dialogs is True  # restored on finish path


def test_batch_controller_busy_guard(tmp_path: Path) -> None:
    _ensure_app()
    store = BatchQueueStore(tmp_path / "q.json")
    job = store.add_job(_job(tmp_path, "job1"))
    win = _fake_win(busy=True)
    ctrl = BatchController(win=win, store=store)  # type: ignore[arg-type]
    finished: list[bool] = []
    ctrl.batch_state_changed.connect(finished.append)

    assert ctrl.start_queue() is False
    assert finished == []
    loaded = store.get_job(job.job_id)
    assert loaded is not None and loaded.status == "pending"


def test_batch_controller_missing_project_skips_starter(tmp_path: Path) -> None:
    _ensure_app()
    store = BatchQueueStore(tmp_path / "q.json")
    ghost = store.add_job(
        BatchJob(
            project_path=str(tmp_path / "ghost.vmt.json"),
            label="ghost",
            preset_id="prores422hq_gray",
            output_dir=str(tmp_path / "out"),
            mode="composite",
        )
    )
    real = store.add_job(_job(tmp_path, "real", mode="composite"))
    win = _fake_win()
    ctrl = BatchController(win=win, store=store)  # type: ignore[arg-type]
    finished: list[bool] = []
    ctrl.batch_state_changed.connect(finished.append)
    load_calls: list[str] = []

    def fake_load(job: BatchJob) -> bool:
        load_calls.append(job.label)
        _schedule(ctrl, lambda: ctrl._on_clip_opened({"path": job.project_path}))
        return True

    def fake_export(job: BatchJob) -> bool:
        out = str(tmp_path / "real.mov")
        _schedule(ctrl, lambda: ctrl._on_export_done(out))
        return True

    ctrl._start_load = fake_load  # type: ignore[method-assign]
    ctrl._start_export = fake_export  # type: ignore[method-assign]

    assert ctrl.start_queue() is True
    assert _pump_until(lambda: finished == [True, False], timeout_s=10.0)

    assert load_calls == ["real"]  # starter never called for missing project
    g = store.get_job(ghost.job_id)
    r = store.get_job(real.job_id)
    assert g is not None and g.status == "failed"
    assert g.error_message.startswith("Project file not found:")
    assert r is not None and r.status == "completed"


def _dialog_store(tmp_path: Path) -> tuple[BatchQueueStore, BatchJob, BatchJob, BatchJob]:
    store = BatchQueueStore(tmp_path / "q.json")
    j1 = store.add_job(
        _job(
            tmp_path,
            "alpha",
            mode="matte",
            preset="prores422hq_gray",
            batch_mode="matte_and_export",
        )
    )
    j2 = store.add_job(
        _job(tmp_path, "beta", mode="composite", preset="png16_sequence", batch_mode="export_only")
    )
    j3 = store.add_job(_job(tmp_path, "gamma", mode="alpha_video", preset="prores4444_alpha"))
    store.mark_failed(j2.job_id, "boom")
    store.update_progress(j2.job_id, 0.4)
    store.mark_completed(j3.job_id, [str(tmp_path / "gamma.mov")])
    return store, j1, j2, j3


def test_queue_dialog_populates_rows_and_idle_buttons(tmp_path: Path) -> None:
    _ensure_app()
    from stridit.app.queue_dialog import QueueDialog

    store, _j1, _j2, _j3 = _dialog_store(tmp_path)
    ctrl = BatchController(win=None, store=store)
    dlg = QueueDialog(None, ctrl)

    def cell(row: int, col: int) -> str:
        item = dlg.table.item(row, col)
        assert item is not None
        return item.text()

    assert dlg.table.rowCount() == 3
    assert cell(0, 0) == "alpha"
    assert cell(0, 1) == "Matte + Export"
    assert cell(0, 2) == "prores422hq_gray"
    assert cell(0, 3) == "pending"
    assert cell(1, 1) == "Export Only"
    assert cell(1, 3) == "failed"
    assert cell(1, 4) == "40"
    assert "boom" in cell(1, 5)
    assert cell(2, 3) == "completed"

    assert dlg.start_btn.isEnabled() is True
    assert dlg.cancel_current_btn.isEnabled() is False
    assert dlg.cancel_queue_btn.isEnabled() is False

    dlg.table.selectRow(1)
    assert dlg.retry_btn.isEnabled() is True
    dlg.table.selectRow(0)
    assert dlg.retry_btn.isEnabled() is False
    dlg.close()


def test_queue_dialog_move_up_persists_order(tmp_path: Path) -> None:
    _ensure_app()
    from stridit.app.queue_dialog import QueueDialog

    store = BatchQueueStore(tmp_path / "q.json")
    j1 = store.add_job(_job(tmp_path, "first"))
    j2 = store.add_job(_job(tmp_path, "second"))
    ctrl = BatchController(win=None, store=store)
    dlg = QueueDialog(None, ctrl)
    dlg.table.selectRow(1)
    assert dlg.move_up_btn.isEnabled() is True
    dlg.move_up_btn.click()

    reloaded = BatchQueueStore(tmp_path / "q.json")
    assert [j.job_id for j in reloaded.list_jobs()] == [j2.job_id, j1.job_id]
    dlg.close()


def test_queue_dialog_open_output_disabled_without_outputs(tmp_path: Path) -> None:
    _ensure_app()
    from stridit.app.queue_dialog import QueueDialog

    store, _j1, _j2, _j3 = _dialog_store(tmp_path)
    dlg = QueueDialog(None, BatchController(win=None, store=store))
    dlg.table.selectRow(0)
    assert dlg.open_output_btn.isEnabled() is False
    dlg.close()


def _make_export_dialog(tmp_path: Path, **kwargs: Any) -> Any:
    from stridit.app.export_dialog import ExportDialog

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"src")
    info = {
        "path": str(src),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
        "avg_frame_rate": "24/1",
    }
    return ExportDialog(info, default_dir=tmp_path / "exports", **kwargs)


def test_export_dialog_add_to_queue_matte_and_export_default(tmp_path: Path) -> None:
    _ensure_app()
    project = tmp_path / "my projekt.vmt.json"
    project.write_text("{}", encoding="utf-8")
    captured: dict[str, Any] = {}

    def handler(params: dict[str, Any]) -> bool:
        captured.update(params)
        return True

    dlg = _make_export_dialog(
        tmp_path, project_path=project, has_mattes=False, add_to_queue_handler=handler
    )
    assert dlg.queue_mode_combo.currentData() == "matte_and_export"
    assert dlg.add_to_queue_btn.isEnabled() is True

    matte_btn = dlg.mode_segmented.button("matte")
    assert matte_btn is not None
    matte_btn.click()
    dlg.preset_combo.setCurrentIndex(dlg.preset_combo.findData("png16_sequence"))
    dlg.alpha_mode_combo.setCurrentIndex(dlg.alpha_mode_combo.findData("straight"))
    dlg.defringe_check.setChecked(True)
    dlg.add_to_queue_btn.click()

    assert captured["preset_id"] == "png16_sequence"
    assert captured["alpha_mode"] == "straight"
    assert captured["defringe_enabled"] is True
    assert captured["mode"] == "matte_and_export"
    assert captured["export_mode"] == "matte"
    assert captured["label"] == "my projekt.vmt"  # Path.stem drops only .json
    assert captured["project_path"] == str(project)
    assert captured["output_dir"] == str(tmp_path / "exports")
    assert dlg.result() == 0  # done(0): closed without emitting an export
    dlg.close()


def test_export_dialog_add_to_queue_export_only_when_has_mattes(tmp_path: Path) -> None:
    _ensure_app()
    project = tmp_path / "proj.vmt.json"
    project.write_text("{}", encoding="utf-8")
    dlg = _make_export_dialog(
        tmp_path,
        project_path=project,
        has_mattes=True,
        add_to_queue_handler=lambda _p: True,
    )
    assert dlg.queue_mode_combo.currentData() == "export_only"
    dlg.close()


def test_export_dialog_add_to_queue_disabled_without_project(tmp_path: Path) -> None:
    _ensure_app()
    dlg = _make_export_dialog(tmp_path, project_path=None, add_to_queue_handler=lambda _p: True)
    assert dlg.add_to_queue_btn.isEnabled() is False
    dlg.close()


def test_batch_controller_double_start_and_load_exception_restores_modal_flag(
    tmp_path: Path,
) -> None:
    _ensure_app()
    store = BatchQueueStore(tmp_path / "q.json")
    j1 = store.add_job(_job(tmp_path, "boom_load", mode="composite"))
    win = _fake_win()
    ctrl = BatchController(win=win, store=store)  # type: ignore[arg-type]
    finished: list[bool] = []
    ctrl.batch_state_changed.connect(finished.append)

    def exploding_load(job: BatchJob) -> bool:
        del job
        raise RuntimeError("bad json")

    ctrl._start_load = exploding_load  # type: ignore[method-assign]

    assert ctrl.start_queue() is True
    # Double-start before QTimer fires is rejected and never corrupts _prev_show_error_dialogs.
    assert ctrl.start_queue() is False
    assert _pump_until(lambda: finished == [True, False], timeout_s=10.0)

    loaded = store.get_job(j1.job_id)
    assert (
        loaded is not None
        and loaded.status == "failed"
        and "Could not load project" in loaded.error_message
    )
    assert win._show_error_dialogs is True

    # shutdown() also restores _show_error_dialogs cleanly if called mid-run.
    ctrl.shutdown()
    assert win._show_error_dialogs is True
    assert ctrl.is_running is False


def test_queue_dialog_start_disabled_when_no_pending_and_destroy_safe(tmp_path: Path) -> None:
    _ensure_app()
    from PySide6.QtWidgets import QApplication

    from stridit.app.queue_dialog import QueueDialog

    store = BatchQueueStore(tmp_path / "q.json")
    j1 = store.add_job(_job(tmp_path, "done_job", mode="composite"))
    store.mark_completed(j1.job_id, [str(tmp_path / "done_job.mov")])
    ctrl = BatchController(win=None, store=store)
    dlg = QueueDialog(None, ctrl)
    assert dlg.start_btn.isEnabled() is False

    dlg.close()
    dlg.deleteLater()
    app = QApplication.instance()
    assert app is not None
    app.processEvents()
    # Emitting controller signals after QueueDialog destruction must not crash.
    ctrl.queue_changed.emit()
    ctrl.batch_state_changed.emit(False)
