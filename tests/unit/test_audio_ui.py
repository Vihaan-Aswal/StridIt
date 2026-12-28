"""Stage 2B viewer audio UI tests (P12): player, sync clock, controls, persistence.

The producer/ring behaviour is exercised against a real bundled-FFmpeg tone
clip. Sink availability depends on the host (offscreen CI has no output
device), so play/clock assertions branch on the player's public
``is_headless`` contract; the deterministic 1x-sync vs wall-fallback clock
selection is verified through ``PlaybackController`` with a stub clock.
"""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from numpy.typing import NDArray
from PySide6.QtMultimedia import QAudio
from PySide6.QtWidgets import QApplication

from stridit.app import audio_player as audio_mod
from stridit.app import playback as playback_mod
from stridit.app.audio_player import (
    MAX_RING_BYTES,
    AudioPlayer,
    _PcmRingBuffer,
    compute_audio_time_s,
)
from stridit.app.playback import PlaybackController
from stridit.app.timeline import TimelineWidget
from stridit.core.config import (
    AppConfig,
    ConfigValidationError,
    load_config,
    validate_config_dict,
)
from stridit.core.errors import FfmpegError
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.pipeline.audio import AudioTrackReader
from stridit.pipeline.ffmpeg_utils import find_executable, windows_creationflags

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_SRC = REPO_ROOT / "src" / "stridit" / "app"


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _ffmpeg() -> str:
    try:
        return find_executable("ffmpeg")
    except FfmpegError:
        pytest.skip("ffmpeg not found via bundled finder; source scripts/dev_env.ps1")


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(
        [_ffmpeg(), *args],
        check=True,
        capture_output=True,
        creationflags=windows_creationflags(),
    )


def _make_tone_clip(out: Path) -> Path:
    _run_ffmpeg(
        [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=10:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2:sample_rate=44100",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(out),
        ]
    )
    return out


def _make_video_only_clip(out: Path) -> Path:
    _run_ffmpeg(
        [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=10:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            str(out),
        ]
    )
    return out


@pytest.fixture(scope="module")
def tone_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_tone_clip(tmp_path_factory.mktemp("audio_ui") / "tone.mp4")


@pytest.fixture(scope="module")
def video_only_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_video_only_clip(tmp_path_factory.mktemp("audio_ui") / "video_only.mp4")


class _NullOutputDevice:
    def isNull(self) -> bool:
        return True


class _StubAudioClock:
    """Deterministic AudioPlayer stand-in for PlaybackController clock tests."""

    def __init__(self) -> None:
        self.muted = False
        self.time_s: float | None = None
        self.play_calls: list[float] = []
        self.pause_calls = 0
        self.seek_calls: list[float] = []

    def play(self, start_time_s: float = 0.0) -> bool:
        self.play_calls.append(start_time_s)
        return True

    def pause(self) -> None:
        self.pause_calls += 1

    def seek(self, time_s: float) -> float:
        self.seek_calls.append(time_s)
        return time_s

    def current_audio_time_s(self) -> float | None:
        return self.time_s


def _make_hw() -> HardwareReport:
    gpu = GpuInfo(
        index=0,
        name="NVIDIA GeForce GTX 1650 Ti",
        vram_total_mb=4096,
        vram_free_mb=3500,
        pci_bus_id="0000:01:00.0",
    )
    return HardwareReport(
        gpus=(gpu,),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=100.0,
        power_source="ac",
    )


# -- pure clock math + ring buffer -------------------------------------------


def test_audio_clock_math_boundaries() -> None:
    assert compute_audio_time_s(1.5, 250_000, True) == pytest.approx(1.75)
    assert compute_audio_time_s(0.0, 0, True) == pytest.approx(0.0)
    assert compute_audio_time_s(2.0, 1_000_000, True) == pytest.approx(3.0)
    assert compute_audio_time_s(1.5, 250_000, False) is None
    assert compute_audio_time_s(1.5, -1, True) is None


def test_ring_buffer_bounded_push_pop_clear_eof() -> None:
    assert MAX_RING_BYTES == 8 * 1024 * 1024
    assert _PcmRingBuffer().capacity == MAX_RING_BYTES
    ring = _PcmRingBuffer(capacity=16)
    assert ring.push(b"0123456789") == 10
    assert ring.size == 10
    assert ring.push(b"abcdefghij") == 6  # truncated at capacity
    assert ring.size == 16
    assert ring.free_bytes == 0
    assert ring.pop(4) == b"0123"
    assert ring.pop_or_eof(100) == (b"456789abcdef", False)
    assert ring.pop(1) == b""
    ring.set_eof()
    assert ring.pop_or_eof(4) == (b"", True)
    assert ring.is_eof is True
    ring.push(b"xy")
    ring.clear()
    assert ring.size == 0
    assert ring.is_eof is False


# -- AudioPlayer: headless, producer, transport -------------------------------


def test_player_headless_no_device_is_silent_noop(
    monkeypatch: pytest.MonkeyPatch, tone_clip: Path
) -> None:
    _ensure_app()
    fake_devices = SimpleNamespace(defaultAudioOutput=lambda: _NullOutputDevice())
    monkeypatch.setattr(audio_mod, "QMediaDevices", fake_devices)
    player = AudioPlayer(volume=0.8, muted=True)
    try:
        assert player.is_headless is True
        assert player.effective_volume == 0.0
        player.load_source(tone_clip)
        assert _wait_until(lambda: player.has_audio_known and player.has_audio)
        assert player.play(0.0) is False
        assert player.is_playing is False
        assert player.current_audio_time_s() is None
        player.seek(1.0)
        assert player.anchor_media_time_s == pytest.approx(1.0)
        player.pause()
        player.stop()
    finally:
        player.close()
    assert player.producer_alive is False


def test_player_producer_fills_bounded_ring_and_seek_reanchors(tone_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    try:
        player.load_source(tone_clip)
        assert _wait_until(lambda: player.buffered_bytes > 0)
        assert player.has_audio is True
        assert player.buffered_bytes <= MAX_RING_BYTES
        assert player.seek(1.25) == pytest.approx(1.25)
        assert player.anchor_media_time_s == pytest.approx(1.25)
        # Seek flushed the ring; the producer refills from the new position.
        assert _wait_until(lambda: player.buffered_bytes > 0)
        assert player.buffered_bytes <= MAX_RING_BYTES
    finally:
        player.close()
    assert player.producer_alive is False
    assert player.buffered_bytes == 0
    assert [t.name for t in threading.enumerate() if t.name == "vmt-audio-producer"] == []


def test_player_play_pause_contract(tone_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    try:
        player.load_source(tone_clip)
        assert _wait_until(lambda: player.has_audio_known)
        started = player.play(0.5)
        if player.is_headless:
            assert started is False
            assert player.current_audio_time_s() is None
        else:
            assert player.anchor_media_time_s == pytest.approx(0.5)
            assert started is True
            assert player.is_playing is True
            current = player.current_audio_time_s()
            assert current is not None
            assert current >= 0.5
        player.pause()
        assert player.is_playing is False
        assert player.current_audio_time_s() is None
        player.pause()  # idempotent
    finally:
        player.close()
    player.shutdown()  # idempotent after close


def test_player_video_only_source_is_noop(video_only_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    try:
        player.load_source(video_only_clip)
        assert _wait_until(lambda: player.has_audio_known)
        assert player.has_audio is False
        assert player.play(0.0) is False
        assert player.current_audio_time_s() is None
        # Video-only producer exits immediately instead of idling.
        assert _wait_until(lambda: not player.producer_alive)
    finally:
        player.close()
    assert player.producer_alive is False


def test_player_seek_non_finite_and_epoch_discards_stale_pcm(
    monkeypatch: pytest.MonkeyPatch, tone_clip: Path
) -> None:
    _ensure_app()
    entered = threading.Event()
    release = threading.Event()
    blocked_once = [False]
    stale_marker = np.full((128, 2), 12345, dtype=np.int16)

    class _SlowFirstRead(AudioTrackReader):
        def read_pcm(self, max_frames: int) -> NDArray[np.int16]:
            if not blocked_once[0]:
                blocked_once[0] = True
                entered.set()
                release.wait(timeout=5.0)
                return stale_marker.copy()
            result: NDArray[np.int16] = super().read_pcm(max_frames)
            return result

    monkeypatch.setattr(audio_mod, "AudioTrackReader", _SlowFirstRead)
    player = AudioPlayer()
    try:
        assert player.seek(math.nan) == 0.0
        assert player.seek(math.inf) == 0.0
        player.load_source(tone_clip)
        assert entered.wait(timeout=5.0)
        # Seek while read_pcm is in flight: stale_marker must be discarded.
        player.seek(0.5)
        release.set()
        assert _wait_until(lambda: player.buffered_bytes > 0)
        raw = player._ring.pop(stale_marker.nbytes)
        assert raw != stale_marker.tobytes()
    finally:
        release.set()
        player.close()


def test_player_volume_and_mute_clamping() -> None:
    _ensure_app()
    player = AudioPlayer(volume=2.0, muted=False)
    try:
        assert player.volume == pytest.approx(1.0)
        player.set_volume(-0.5)
        assert player.volume == pytest.approx(0.0)
        player.set_volume(math.nan)
        assert player.volume == pytest.approx(0.0)
        player.set_volume(0.25)
        assert player.effective_volume == pytest.approx(0.25)
        player.set_muted(True)
        assert player.muted is True
        assert player.effective_volume == pytest.approx(0.0)
        assert player.volume == pytest.approx(0.25)
        player.set_muted(False)
        assert player.effective_volume == pytest.approx(0.25)
    finally:
        player.close()


def test_close_joins_producer_within_half_second(tone_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    player.load_source(tone_clip)
    assert _wait_until(lambda: player.buffered_bytes > 0)
    start = time.perf_counter()
    player.close()
    elapsed = time.perf_counter() - start
    assert elapsed <= 0.5
    assert player.producer_alive is False


def test_no_blocking_qt_tokens_on_gui_audio_path() -> None:
    # Producer-thread waits are off-thread by design; the GUI-thread entry
    # points in these modules must contain no event-loop or sleep calls.
    for name in ("audio_player.py", "playback.py", "timeline.py"):
        text = (APP_SRC / name).read_text(encoding="utf-8")
        assert "QEventLoop" not in text, name
        assert "time.sleep" not in text, name
    playback_text = (APP_SRC / "playback.py").read_text(encoding="utf-8")
    assert ".wait(" not in playback_text


class _FakeSink:
    """Qt sink stub with controllable state/processed clock (real producer)."""

    def __init__(self, start_state: QAudio.State) -> None:
        self._start_state = start_state
        self.state_value = QAudio.State.StoppedState
        self.processed_usecs = 0
        self.volume_value = 1.0

    def start(self, device: object) -> None:
        del device
        self.state_value = self._start_state

    def stop(self) -> None:
        self.state_value = QAudio.State.StoppedState

    def setVolume(self, volume: float) -> None:
        self.volume_value = volume

    def processedUSecs(self) -> int:
        return self.processed_usecs

    def state(self) -> QAudio.State:
        return self.state_value


def test_player_eof_clock_returns_none_after_drain(tone_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    sink = _FakeSink(QAudio.State.ActiveState)
    player._sink = cast(Any, sink)
    try:
        player.load_source(tone_clip)
        # Real producer decodes the whole 2 s clip and reaches EOF.
        assert _wait_until(lambda: player._ring.is_eof and player.has_audio)
        assert player.play(0.0) is True
        sink.processed_usecs = 250_000
        assert player.current_audio_time_s() == pytest.approx(0.25)
        # play() re-seeked the producer to the anchor; let it decode to EOF
        # again (the realtime playthrough endpoint) before draining.
        assert _wait_until(lambda: player._ring.is_eof and player.buffered_bytes > 0)
        drained = player._device.readData(10_000_000)
        assert len(drained) > 0
        assert player.buffered_bytes == 0
        # EOF + drained ring: frozen processedUSecs must not pin the clock.
        assert player.current_audio_time_s() is None
        # Real Qt goes Idle at EOF; still None (wall-clock fallback).
        sink.state_value = QAudio.State.IdleState
        assert player.current_audio_time_s() is None
    finally:
        player.close()


def test_player_startup_idle_transient_still_reports_anchor(tone_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    sink = _FakeSink(QAudio.State.IdleState)
    player._sink = cast(Any, sink)
    try:
        player.load_source(tone_clip)
        assert _wait_until(lambda: player.has_audio_known and player.has_audio)
        assert player.play(0.5) is True
        # Idle before the sink ever became Active: anchor, not None.
        assert player.current_audio_time_s() == pytest.approx(0.5)
        sink.state_value = QAudio.State.ActiveState
        sink.processed_usecs = 250_000
        assert player.current_audio_time_s() == pytest.approx(0.75)
        sink.state_value = QAudio.State.IdleState
        assert player.current_audio_time_s() is None
    finally:
        player.close()


def test_rapid_loads_leave_single_active_generation(tone_clip: Path, video_only_clip: Path) -> None:
    _ensure_app()
    player = AudioPlayer()
    try:
        player.load_source(tone_clip)
        assert _wait_until(lambda: player.buffered_bytes > 0)
        first_generation = player.producer_generation
        for path in (video_only_clip, tone_clip, video_only_clip, tone_clip):
            player.load_source(path)
        assert player.producer_generation > first_generation
        assert _wait_until(lambda: player.active_producer_count == 1)
        assert _wait_until(lambda: player.has_audio_known and player.has_audio)
        assert player.source_path == tone_clip
    finally:
        player.close()
    assert player.active_producer_count == 0
    assert [t.name for t in threading.enumerate() if t.name == "vmt-audio-producer"] == []


def test_stuck_producer_cannot_resurrect_into_new_source(
    monkeypatch: pytest.MonkeyPatch, tone_clip: Path, video_only_clip: Path
) -> None:
    _ensure_app()
    entered = threading.Event()
    release = threading.Event()
    blocked_once = [False]

    class _BlockingReader(AudioTrackReader):
        def read_pcm(self, max_frames: int) -> NDArray[np.int16]:
            if not blocked_once[0]:
                blocked_once[0] = True
                entered.set()
                release.wait(timeout=5.0)
            result: NDArray[np.int16] = super().read_pcm(max_frames)
            return result

    monkeypatch.setattr(audio_mod, "AudioTrackReader", _BlockingReader)
    player = AudioPlayer()
    try:
        player.load_source(tone_clip)
        assert entered.wait(timeout=5.0)  # producer A stuck in its first read
        old_thread = player._producer_thread
        old_generation = player.producer_generation
        # Load B while A is stuck: the 0.5 s join times out, but the
        # generation token invalidates A and B gets a fresh stop event.
        player.load_source(video_only_clip)
        assert player.producer_generation > old_generation
        release.set()
        assert _wait_until(lambda: old_thread is not None and not old_thread.is_alive())
        assert _wait_until(lambda: player.has_audio_known and player.active_producer_count == 0)
        assert player.has_audio is False  # B owns state; A never overwrote it
        assert player.source_path == video_only_clip
    finally:
        release.set()
        player.close()
    assert player.active_producer_count == 0


# -- config persistence --------------------------------------------------------


def test_config_audio_defaults_and_validation() -> None:
    defaults = validate_config_dict({})
    assert defaults.audio_volume == pytest.approx(1.0)
    assert defaults.audio_muted is False
    custom = validate_config_dict({"audio_volume": 0.3, "audio_muted": True})
    assert custom.audio_volume == pytest.approx(0.3)
    assert custom.audio_muted is True
    for bad in (
        {"audio_volume": 1.5},
        {"audio_volume": -0.1},
        {"audio_volume": "loud"},
        {"audio_volume": True},
        {"audio_muted": "yes"},
        {"audio_muted": 1},
    ):
        with pytest.raises(ConfigValidationError):
            validate_config_dict(bad)


def test_config_audio_roundtrip(stridit_data_dir: Path) -> None:
    cfg = AppConfig(audio_volume=0.42, audio_muted=True)
    from stridit.core.config import save_config

    save_config(cfg)
    loaded = load_config()
    assert loaded.audio_volume == pytest.approx(0.42)
    assert loaded.audio_muted is True


# -- PlaybackController sync / fallback ---------------------------------------


def test_playback_syncs_1x_to_audio_clock() -> None:
    _ensure_app()
    stub = _StubAudioClock()
    ctrl = PlaybackController()
    ctrl.attach_audio_player(cast(AudioPlayer, stub))
    ctrl.configure(frame_count=240, fps=24.0)
    ctrl.play()
    assert stub.play_calls == [0.0]
    stub.time_s = 0.5  # 12 frames at 24 fps, regardless of wall clock
    ctrl._on_tick()
    assert ctrl.current_frame == 12
    stub.time_s = 1.0
    ctrl._on_tick()
    assert ctrl.current_frame == 24
    ctrl.pause()
    assert stub.pause_calls >= 1


def test_playback_muted_falls_back_to_wall_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_app()
    fake_now = [100.0]
    monkeypatch.setattr(playback_mod.time, "perf_counter", lambda: fake_now[0])  # type: ignore[attr-defined]
    stub = _StubAudioClock()
    stub.muted = True
    stub.time_s = 10.0  # would jump far ahead if the audio clock were used
    ctrl = PlaybackController()
    ctrl.attach_audio_player(cast(AudioPlayer, stub))
    ctrl.configure(frame_count=240, fps=24.0)
    ctrl.play()
    fake_now[0] = 100.125  # 3 frames of wall time
    ctrl._on_tick()
    assert ctrl.current_frame == 3


def test_playback_headless_none_clock_falls_back_to_wall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_app()
    fake_now = [200.0]
    monkeypatch.setattr(playback_mod.time, "perf_counter", lambda: fake_now[0])  # type: ignore[attr-defined]
    stub = _StubAudioClock()  # time_s stays None (headless/no-audio)
    ctrl = PlaybackController()
    ctrl.attach_audio_player(cast(AudioPlayer, stub))
    ctrl.configure(frame_count=240, fps=24.0)
    ctrl.play()
    fake_now[0] = 200.25
    ctrl._on_tick()
    assert ctrl.current_frame == 6


def test_playback_reverse_and_shuttle_use_wall_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_app()
    fake_now = [300.0]
    monkeypatch.setattr(playback_mod.time, "perf_counter", lambda: fake_now[0])  # type: ignore[attr-defined]
    stub = _StubAudioClock()
    stub.time_s = 5.0
    ctrl = PlaybackController()
    ctrl.attach_audio_player(cast(AudioPlayer, stub))
    ctrl.configure(frame_count=240, fps=24.0)
    ctrl.set_current_frame(48)
    ctrl.play(rate=-1.0)
    assert stub.play_calls == []  # reverse never starts the sink
    fake_now[0] = 300.125
    ctrl._on_tick()
    assert ctrl.current_frame == 45

    fake_now[0] = 400.0
    ctrl.play(rate=2.0)
    fake_now[0] = 400.125
    ctrl._on_tick()
    assert ctrl.current_frame == 51  # 45 + 2x * 3 frames
    for bad_rate in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            ctrl.play(rate=bad_rate)


def test_playback_pause_seek_step_stop_audio() -> None:
    _ensure_app()
    stub = _StubAudioClock()
    stub.time_s = 0.0
    ctrl = PlaybackController()
    ctrl.attach_audio_player(cast(AudioPlayer, stub))
    ctrl.configure(frame_count=240, fps=24.0)
    ctrl.play()
    assert stub.play_calls == [0.0]
    pauses_after_play = stub.pause_calls  # configure() already paused once
    # Seek while 1x-playing re-anchors the audio clock (no pause).
    ctrl.set_current_frame(24)
    assert stub.seek_calls == [1.0]
    assert stub.pause_calls == pauses_after_play
    # Pause (scrub path) always stops audio, even when already paused.
    ctrl.pause()
    assert stub.pause_calls == pauses_after_play + 1
    ctrl.pause()
    assert stub.pause_calls == pauses_after_play + 2
    # Step while paused still guarantees a silent sink.
    ctrl.step(1)
    assert stub.pause_calls == pauses_after_play + 3
    assert ctrl.is_playing is False


def test_playback_rate_change_to_1x_resyncs_audio() -> None:
    _ensure_app()
    stub = _StubAudioClock()
    ctrl = PlaybackController()
    ctrl.attach_audio_player(cast(AudioPlayer, stub))
    ctrl.configure(frame_count=240, fps=24.0)
    ctrl.set_current_frame(48)
    ctrl.play(rate=2.0)
    assert stub.play_calls == []
    ctrl.set_playback_rate(1.0)
    assert stub.play_calls == [2.0]  # frame 48 / 24 fps
    ctrl.set_playback_rate(-1.0)
    assert stub.pause_calls >= 1  # leaving 1x stops the sink
    assert ctrl.playback_rate == pytest.approx(-1.0)


# -- TimelineWidget transport audio controls ----------------------------------


def test_timeline_mute_and_volume_controls() -> None:
    _ensure_app()
    bar = TimelineWidget()
    muted_events: list[bool] = []
    volume_events: list[int] = []
    bar.mute_toggled.connect(muted_events.append)
    bar.volume_changed.connect(volume_events.append)

    bar.set_audio_volume(30)
    assert bar.audio_volume() == 30
    assert volume_events == []  # programmatic set does not emit
    bar.volume_slider.setValue(40)
    assert volume_events == [40]

    bar.set_audio_muted(True)
    assert bar.is_audio_muted() is True
    assert bar.mute_btn.text() == "Unmute"
    assert muted_events == []
    bar.mute_btn.click()
    assert muted_events == [False]
    assert bar.mute_btn.text() == "Mute"
    assert "Ctrl+M" in bar.mute_btn.toolTip()

    bar.set_audio_volume(150)
    assert bar.audio_volume() == 100
    bar.set_audio_volume(-5)
    assert bar.audio_volume() == 0


# -- MainWindow integration -----------------------------------------------------


def test_main_window_audio_controls_persist_and_teardown(
    stridit_data_dir: Path, tone_clip: Path
) -> None:
    _ensure_app()
    from stridit.app.main_window import MainWindow

    win = MainWindow(
        config=AppConfig(audio_volume=0.4, audio_muted=True),
        hardware_report=_make_hw(),
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    try:
        assert win.audio_player.volume == pytest.approx(0.4)
        initial_player_muted = win.audio_player.muted
        assert initial_player_muted is True
        assert win.playback.audio_player is win.audio_player
        assert win.timeline_bar.audio_volume() == 40
        initial_timeline_muted = win.timeline_bar.is_audio_muted()
        assert initial_timeline_muted is True
        sequences = [sc.key().toString() for sc in win._shortcuts]
        assert "Ctrl+M" in sequences

        win.toggle_audio_mute()
        cfg_muted = win.config.audio_muted
        persisted_muted = load_config().audio_muted
        player_muted = win.audio_player.muted
        assert cfg_muted == False  # noqa: E712
        assert persisted_muted == False  # noqa: E712
        assert player_muted == False  # noqa: E712
        assert win.timeline_bar.mute_btn.text() == "Mute"

        win._on_audio_volume_changed(25)
        assert win.config.audio_volume == pytest.approx(0.25)
        win._flush_audio_config()
        assert load_config().audio_volume == pytest.approx(0.25)
        assert win.audio_player.volume == pytest.approx(0.25)

        win.audio_player.load_source(tone_clip)
        assert _wait_until(lambda: win.audio_player.buffered_bytes > 0)
        win.close_video()
        assert win.audio_player.source_path is None
        assert _wait_until(lambda: not win.audio_player.producer_alive)
        assert win.audio_player.buffered_bytes == 0

        win.audio_player.load_source(tone_clip)
        assert _wait_until(lambda: win.audio_player.buffered_bytes > 0)
        win.shutdown_services()
        assert win.audio_player.producer_alive is False
        win.shutdown_services()  # idempotent
    finally:
        win.close()
