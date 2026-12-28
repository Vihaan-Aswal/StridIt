"""Integration tests for M1 UI flows (M1-07..11, FR-M01..M06, NFR-P6)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.core.identity import CONFIG_FILENAME
from stridit.core.workspace import WorkspaceManager
from tests.conftest import UIStallWatchdog

C5_ROT_CLIP = Path(r".stridit_dev\fixtures\clips\C5_vfr_rot90.mp4")


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def _spin_until(
    app: QApplication,
    watchdog: UIStallWatchdog,
    predicate: Callable[[], bool],
    timeout_s: float = 20.0,
) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        watchdog.heartbeat()
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        if predicate():
            return True
        time.sleep(0.005)
    return False


@pytest.mark.serial_watchdog
def test_ui_open_scrub_coalesce_playback_range_inspector_and_close(
    stridit_data_dir: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    app = _ensure_offscreen_app()
    clip = synthetic_clip_factory(
        name="ui_clip.mp4", width=640, height=360, fps=24, duration_sec=1.0
    )
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    win.show()
    app.processEvents()

    violation_ms = float(os.environ.get("STRIDIT_WATCHDOG_VIOLATION_MS", "100.0"))
    watchdog = UIStallWatchdog(warn_ms=50.0, violation_ms=violation_ms, poll_interval_sec=0.01)
    try:
        with watchdog:
            win.open_video(clip)
            assert _spin_until(app, watchdog, lambda: win.current_source_info is not None)
            assert _spin_until(app, watchdog, lambda: win.viewer_panel.current_index == 0)

            assert win.close_clip_action.isEnabled() is True
            assert win.inspector_panel.warning_texts  # no_color_tags on synthetic clip

            # Rapid burst of slider moves -> latest-frame-wins coalescing lands on 19
            for idx in range(1, 20):
                win.timeline_bar.slider.setValue(idx)
            assert _spin_until(app, watchdog, lambda: win.viewer_panel.current_index == 19)

            # In/Out range & viewer zoom/mode
            win.timeline_bar.slider.setValue(4)
            win.set_in_point()
            win.timeline_bar.slider.setValue(12)
            win.set_out_point()
            assert (win.in_frame, win.out_frame) == (4, 12)
            assert "4–12" in win.timeline_bar.range_label.text()

            win.viewer_panel.zoom_100()
            win.viewer_panel.fit_to_view()
            mode = win.viewer_panel.cycle_display_mode()
            assert mode == "outline"

            # Close clip deletes ephemeral session and resets UI
            win.close_video()
            app.processEvents()
            assert win.viewer_panel.has_frame is False
            assert win.current_source_info is None
            assert list(ws.sessions_dir.iterdir()) == []

            cfg_file = stridit_data_dir / CONFIG_FILENAME
            if cfg_file.exists():
                assert str(clip) not in cfg_file.read_text(encoding="utf-8")

        assert watchdog.violations_ms == []
    finally:
        win.close()
        app.processEvents()


def test_ui_corrupt_file_shows_friendly_error_and_cleans_session(
    tmp_path: Path,
    stridit_data_dir: Path,
) -> None:
    app = _ensure_offscreen_app()
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a valid mp4 header" * 16)

    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    win.show()
    app.processEvents()

    watchdog = UIStallWatchdog(warn_ms=50.0, violation_ms=100.0)
    try:
        with watchdog:
            win.open_video(corrupt)
            assert _spin_until(app, watchdog, lambda: win.last_error_message is not None)
            assert win.last_error_message is not None
            assert "Invalid input:" in win.last_error_message
            assert win.current_source_info is None
            assert list(ws.sessions_dir.iterdir()) == []
    finally:
        win.close()
        app.processEvents()


def test_ui_inspector_shows_vfr_and_rotation_warnings(stridit_data_dir: Path) -> None:
    if not C5_ROT_CLIP.exists():
        return
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    win.show()
    app.processEvents()

    watchdog = UIStallWatchdog(warn_ms=50.0, violation_ms=100.0)
    try:
        with watchdog:
            win.open_video(C5_ROT_CLIP)
            assert _spin_until(app, watchdog, lambda: win.current_source_info is not None)
            joined = "\n".join(win.inspector_panel.warning_texts)
            assert "variable frame rate" in joined
            assert "rotated by" in joined
    finally:
        win.close()
        app.processEvents()
