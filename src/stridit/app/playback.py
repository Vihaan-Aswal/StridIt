"""Source-frame-rate playback controller with wall-clock frame dropping (M1-07, FR-M02).

1x forward playback syncs to the audio sink clock when an ``AudioPlayer``
is attached and reporting a media time; every other case (reverse,
shuttle/rate != 1, muted, no-audio, headless) falls back to the monotonic
wall clock anchored at play/seek time.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, QTimer, Signal

if TYPE_CHECKING:
    from stridit.app.audio_player import AudioPlayer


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
        self._playback_rate: float = 1.0
        self._audio_player: AudioPlayer | None = None

        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_tick)

    def _schedule_next_tick(self) -> None:
        if not self._playing or self._frame_count <= 1:
            return
        frame_period_s = 1.0 / max(1.0, self._fps * abs(self._playback_rate))
        if self._audio_clock_offset_frames() is not None:
            delay_ms = max(1, min(10, int(round(frame_period_s * 500.0))))
        else:
            elapsed = max(0.0, time.perf_counter() - self._anchor_time)
            next_idx = int(elapsed * self._fps * abs(self._playback_rate)) + 1
            next_t = next_idx * frame_period_s
            delay_ms = max(1, int(round((next_t - elapsed) * 1000.0)))
        self._timer.start(delay_ms)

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

    @property
    def playback_rate(self) -> float:
        return self._playback_rate

    @property
    def audio_player(self) -> AudioPlayer | None:
        return self._audio_player

    def attach_audio_player(self, player: AudioPlayer | None) -> None:
        """Attach (or detach) the audio clock source for 1x sync."""
        if self._audio_player is not None and self._audio_player is not player:
            self._audio_player.pause()
        self._audio_player = player
        if player is not None and self._playing and self._playback_rate == 1.0:
            player.play(self._current_frame / self._fps)

    def _start_audio(self) -> None:
        if self._audio_player is not None and self._playback_rate == 1.0:
            self._audio_player.play(self._current_frame / self._fps)

    def _stop_audio(self) -> None:
        if self._audio_player is not None:
            self._audio_player.pause()

    def configure(self, frame_count: int, fps: float) -> None:
        self.pause()
        self._frame_count = max(0, frame_count)
        self._fps = fps if fps > 0.0 else 24.0
        self._current_frame = 0
        self._in_frame = None
        self._out_frame = None
        self._playback_rate = 1.0

    def reset(self) -> None:
        self.pause()
        self._frame_count = 0
        self._fps = 24.0
        self._current_frame = 0
        self._in_frame = None
        self._out_frame = None
        self._playback_rate = 1.0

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
            if self._playback_rate == 1.0 and self._audio_player is not None:
                self._audio_player.seek(clamped / self._fps)
        if emit:
            self.frame_requested.emit(clamped)
        return clamped

    def seek(self, index: int) -> int:
        """Seek to ``index`` (stopping audio unless 1x playback continues)."""
        if self._playing and self._playback_rate == 1.0 and self._audio_player is not None:
            return self.set_current_frame(index, emit=True)
        self.pause()
        return self.set_current_frame(index, emit=True)

    def play(self, rate: float = 1.0) -> None:
        if not math.isfinite(rate) or rate == 0.0:
            raise ValueError(f"playback rate must be finite and non-zero, got {rate!r}")
        if self._frame_count <= 1:
            return
        if self._playing and rate == self._playback_rate:
            return
        lo, hi = self._effective_bounds()
        if self._current_frame < lo or self._current_frame > hi:
            self._current_frame = lo
        self._playback_rate = float(rate)
        self._anchor_time = time.perf_counter()
        self._anchor_frame = self._current_frame
        was_playing = self._playing
        self._playing = True
        # Audio sync only for 1x forward; any other rate stops the sink.
        if self._playback_rate == 1.0:
            self._start_audio()
        elif self._audio_player is not None:
            self._audio_player.pause()
        self._schedule_next_tick()
        if not was_playing:
            self.playing_changed.emit(True)

    def set_playback_rate(self, rate: float) -> None:
        """Change rate mid-playback; 1x (re)syncs audio, others stop it."""
        if self._playing:
            self.play(rate)
        else:
            if not math.isfinite(rate) or rate == 0.0:
                raise ValueError(f"playback rate must be finite and non-zero, got {rate!r}")
            self._playback_rate = float(rate)

    def pause(self) -> None:
        # Always stop audio, even when video was not playing, so scrub /
        # seek / clip-close / shutdown callers can rely on a silent sink.
        self._stop_audio()
        if not self._playing:
            return
        self._playing = False
        self._timer.stop()
        self.playing_changed.emit(False)

    def stop(self) -> None:
        self.pause()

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

    def _audio_clock_offset_frames(self) -> int | None:
        """Frame offset from the audio clock, or None for wall fallback."""
        if self._playback_rate != 1.0 or self._audio_player is None:
            return None
        if self._audio_player.muted:
            return None
        media_time = self._audio_player.current_audio_time_s()
        if media_time is None:
            return None
        anchor_media_time = self._anchor_frame / self._fps
        return round((media_time - anchor_media_time) * self._fps)

    def _on_tick(self) -> None:
        if not self._playing or self._frame_count <= 1:
            return
        lo, hi = self._effective_bounds()
        span = max(1, hi - lo + 1)
        audio_offset = self._audio_clock_offset_frames()
        if audio_offset is not None:
            offset = audio_offset
        else:
            elapsed = max(0.0, time.perf_counter() - self._anchor_time)
            offset = int(elapsed * self._fps * self._playback_rate)
        rel = (self._anchor_frame - lo + offset) % span
        target = lo + rel
        if (
            self._playback_rate > 0.0
            and target < self._current_frame
            and self._current_frame >= hi - 1
            and target <= lo + 1
        ):
            self._anchor_time = time.perf_counter()
            self._anchor_frame = target
            if self._playback_rate == 1.0 and self._audio_player is not None:
                self._audio_player.seek(target / self._fps)
        if target != self._current_frame:
            self._current_frame = target
            self.frame_requested.emit(target)
        self._schedule_next_tick()
