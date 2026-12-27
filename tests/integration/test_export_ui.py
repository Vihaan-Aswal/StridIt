"""Integration tests for M2 ExportDialog, MainWindow export/cancel, and Inspector polish."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from stridit.app.export_dialog import ExportDialog, ExportRequest
from stridit.app.main_window import MainWindow
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.fidelity import probe_export_fidelity


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def _spin_until(app: QApplication, predicate: Callable[[], bool], timeout_s: float = 30.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_export_dialog_presets_range_disk_preflight_and_overwrite(
    tmp_path: Path, monkeypatch: object
) -> None:
    _ensure_offscreen_app()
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

    # 1. Default mode (composite) + In/Out range
    dlg = ExportDialog(info, in_frame=10, out_frame=29, default_dir=tmp_path / "exports")
    assert dlg.selected_mode() == "composite"
    assert dlg.selected_preset() == "prores422hq_gray"
    assert dlg.selected_range() == (10, 20)
    assert dlg.export_btn.isEnabled() is True

    # 2. Disk-full blocking (T-D05)
    dlg_full = ExportDialog(info, default_dir=tmp_path / "exports", reserve_bytes=10**15)
    assert dlg_full.export_btn.isEnabled() is False
    assert dlg_full.try_accept() is False
    assert dlg_full.last_error is not None

    # 3. >80% free-space warning (M2-07)
    class _Usage:
        def __init__(self, free: int) -> None:
            self.total = 10 * 1024**3
            self.used = self.total - free
            self.free = free

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(1 * 1024**2))  # type: ignore[attr-defined]
    dlg_warn = ExportDialog(info, default_dir=tmp_path / "exports", reserve_bytes=0)
    assert "80%" in dlg_warn.space_banner.text()

    # 4. Overwrite decline vs confirm (M2-06, T-D07)
    monkeypatch.undo()  # type: ignore[attr-defined]
    out_dir = tmp_path / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = out_dir / "clip_composite.mp4"
    existing.write_bytes(b"existing")

    dlg_decline = ExportDialog(info, default_dir=out_dir, confirm_overwrite=lambda _p: False)
    assert dlg_decline.try_accept() is False
    assert dlg_decline.last_error is not None and "declined" in dlg_decline.last_error

    dlg_confirm = ExportDialog(info, default_dir=out_dir, confirm_overwrite=lambda _p: True)
    assert dlg_confirm.try_accept() is True
    assert dlg_confirm.request is not None
    assert dlg_confirm.request.overwrite is True


def test_main_window_export_progress_complete_and_cancel(
    tmp_path: Path,
    stridit_data_dir: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    app = _ensure_offscreen_app()
    clip = synthetic_clip_factory(
        name="ui_exp.mp4", width=320, height=180, fps=24, duration_sec=0.5
    )
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    win.show()
    app.processEvents()

    try:
        win.open_video(clip)
        assert _spin_until(app, lambda: win.current_source_info is not None)
        assert win.export_action.isEnabled() is True

        # Concise container label in Inspector (no raw mov,mp4,m4a,...)
        codec_text = win.inspector_panel._fields["codec"].text()
        assert "MP4" in codec_text
        assert "m4a" not in codec_text

        # 1. Run real export through JobManager + ExportWorker
        dest = tmp_path / "ui_out.mov"
        req = ExportRequest(
            mode="matte",
            preset="prores422hq_gray",
            dest=dest,
            start_frame=0,
            frame_count=12,
            overwrite=False,
        )
        win.start_export(req)
        assert _spin_until(app, lambda: win.last_export_path is not None)
        assert dest.is_file()
        assert not win.export_progress_bar.isVisible()
        assert win.jobs.sleep_inhibitor.is_active is False

        ft = probe_export_fidelity(dest)
        assert (ft.frame_count, ft.display_w, ft.display_h) == (12, 320, 180)

        # 2. Run slow export and cancel mid-flight (M2-11 <= 2 s)
        cancel_dest = tmp_path / "ui_cancel.mov"
        cancel_req = ExportRequest(
            mode="matte",
            preset="prores422hq_gray",
            dest=cancel_dest,
            start_frame=0,
            frame_count=30,
            overwrite=False,
        )

        def _slow_provider(_idx: int, fw: int, fh: int, _fmt: str) -> bytes:
            time.sleep(0.04)
            return bytes([128]) * (fw * fh)

        win.start_export(cancel_req, frame_provider=_slow_provider)
        assert _spin_until(app, lambda: win.export_progress_bar.value() >= 2)
        t0 = time.perf_counter()
        win.cancel_active_job()
        assert (time.perf_counter() - t0) <= 2.0
        assert _spin_until(app, lambda: not win.cancel_job_btn.isVisible())
        assert not cancel_dest.exists()
        assert not (tmp_path / "ui_cancel.partial.mov").exists()
    finally:
        win.close()
        app.processEvents()
