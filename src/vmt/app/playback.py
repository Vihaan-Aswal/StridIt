"""Source-frame-rate playback controller with wall-clock frame dropping (M1-07, FR-M02).

Audio playback is out of scope in v1.
"""

from __future__ import annotations

import time

from PySide6.QtCore import QObject, Qt, QTimer, Signal


class PlaybackController(QObject):
    """Paces preview playback at source frame rate without blocking the UI thread."""

    frame_requested = Signal(int)
    playing_changed = Signal(bool)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._frame_count: int = 0
        self._fps: float = 24.0
        self._current_frame: int = 0
        self._in_frame: int | None = None
        self._out_frame: int | None = None
        self._playing: bool = False
        self._anchor_time: float = 0.0
        self._anchor_frame: int = 0

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(10)
        self._timer.timeout.connect(self._on_tick)

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def current_frame(self) -> int:
        return self._current_frame

    def configure(self, frame_count: int, fps: float) -> None:
        self.pause()
        self._frame_count = max(0, frame_count)
        self._fps = fps if fps > 0.0 else 24.0
        self._current_frame = 0
        self._in_frame = None
        self._out_frame = None

    def reset(self) -> None:
        self.pause()
        self._frame_count = 0
        self._fps = 24.0
        self._current_frame = 0
        self._in_frame = None
        self._out_frame = None

    def set_range(self, in_frame: int | None, out_frame: int | None) -> None:
        self._in_frame = in_frame
        self._out_frame = out_frame

    def clear_range(self) -> None:
        self._in_frame = None
        self._out_frame = None

    def _effective_bounds(self) -> tuple[int, int]:
        if self._frame_count <= 0:
            return 0, 0
        lo = 0 if self._in_frame is None else max(0, min(self._in_frame, self._frame_count - 1))
        hi = (
            self._frame_count - 1
            if self._out_frame is None
            else max(0, min(self._out_frame, self._frame_count - 1))
        )
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi

    def set_current_frame(self, index: int, *, emit: bool = False) -> int:
        if self._frame_count <= 0:
            self._current_frame = 0
            return 0
        clamped = max(0, min(index, self._frame_count - 1))
        self._current_frame = clamped
        if self._playing:
            self._anchor_time = time.perf_counter()
            self._anchor_frame = clamped
        if emit:
            self.frame_requested.emit(clamped)
        return clamped

    def play(self) -> None:
        if self._frame_count <= 1 or self._playing:
            return
        lo, hi = self._effective_bounds()
        if self._current_frame < lo or self._current_frame > hi:
            self._current_frame = lo
        self._anchor_time = time.perf_counter()
        self._anchor_frame = self._current_frame
        self._playing = True
        self._timer.start()
        self.playing_changed.emit(True)

    def pause(self) -> None:
        if not self._playing:
            return
        self._playing = False
        self._timer.stop()
        self.playing_changed.emit(False)

    def toggle_play(self) -> None:
        if self._playing:
            self.pause()
        else:
            self.play()

    def step(self, delta: int) -> int:
        self.pause()
        return self.set_current_frame(self._current_frame + delta, emit=True)

    def go_home(self) -> int:
        self.pause()
        lo, _ = self._effective_bounds()
        return self.set_current_frame(lo, emit=True)

    def go_end(self) -> int:
        self.pause()
        _, hi = self._effective_bounds()
        return self.set_current_frame(hi, emit=True)

    def _on_tick(self) -> None:
        if not self._playing or self._frame_count <= 1:
            return
        lo, hi = self._effective_bounds()
        span = max(1, hi - lo + 1)
        elapsed = max(0.0, time.perf_counter() - self._anchor_time)
        offset = int(elapsed * self._fps)
        rel = (self._anchor_frame - lo + offset) % span
        target = lo + rel
        if target != self._current_frame:
            self._current_frame = target
            self.frame_requested.emit(target)
