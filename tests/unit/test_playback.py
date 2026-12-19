"""Unit tests for M1-07 PlaybackController (source-rate pacing, frame drop, range)."""

from __future__ import annotations

import os

from PySide6.QtWidgets import QApplication

from stridit.app import playback as playback_mod
from stridit.app.playback import PlaybackController


def _ensure_core_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def test_playback_step_home_end_and_clamping() -> None:
    _ensure_core_app()
    ctrl = PlaybackController()
    requested: list[int] = []
    ctrl.frame_requested.connect(requested.append)

    ctrl.configure(frame_count=20, fps=24.0)
    assert ctrl.step(1) == 1
    assert ctrl.step(10) == 11
    assert ctrl.step(50) == 19
    assert ctrl.step(-5) == 14
    assert ctrl.go_home() == 0
    assert ctrl.go_end() == 19
    assert requested == [1, 11, 19, 14, 0, 19]


def test_playback_wall_clock_frame_drop_and_range_loop(monkeypatch: object) -> None:
    _ensure_core_app()
    fake_now = [100.0]

    def _fake_perf_counter() -> float:
        return fake_now[0]

    monkeypatch.setattr(playback_mod.time, "perf_counter", _fake_perf_counter)  # type: ignore[attr-defined]

    ctrl = PlaybackController()
    requested: list[int] = []
    ctrl.frame_requested.connect(requested.append)

    ctrl.configure(frame_count=30, fps=24.0)
    ctrl.set_range(5, 10)  # 6-frame loop: 5, 6, 7, 8, 9, 10
    ctrl.play()
    assert ctrl.is_playing is True
    assert ctrl.current_frame == 5

    # 3-frame wall-clock jump (3 / 24s = 0.125s): intermediate frames dropped -> lands on 8
    fake_now[0] = 100.125
    ctrl._on_tick()
    assert ctrl.current_frame == 8
    assert requested[-1] == 8

    # Simulate another 4 frames (total 7 frames from 5 -> wraps 5 + (7 % 6) = 6)
    fake_now[0] = 100.0 + (7.0 / 24.0)
    ctrl._on_tick()
    assert ctrl.current_frame == 6

    ctrl.clear_range()
    assert ctrl.go_home() == 0
    assert ctrl.is_playing is False
