"""Synchronized viewer audio playback via QtMultimedia (P12, FR-M02).

A background producer thread exclusively owns ``AudioTrackReader`` (and its
``av.Container``) and decodes ahead into a lock-protected bounded PCM ring
buffer (<= 8 MiB). A non-blocking ``QIODevice`` feeds ``QAudioSink`` on the
GUI thread; the producer thread never touches Qt objects. The sink clock is
the master clock for 1x forward playback: ``anchor_media_time_s`` is reset
on every play/seek and the current media time is anchor + processed time.
Headless systems (no default audio output) degrade to a silent no-op.

No blocking calls exist on the GUI thread: no event loop spinning and no
unbounded joins (teardown joins with a 0.5 s cap). All decoding and all
producer-side waiting happen on the producer thread.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import threading
from pathlib import Path
from types import TracebackType

os.environ.setdefault("QT_MEDIA_BACKEND", "windows")

from PySide6.QtCore import QIODevice, QObject
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices

from stridit.pipeline.audio import TARGET_CHANNELS, TARGET_SAMPLE_RATE, AudioTrackReader

logger = logging.getLogger(__name__)

#: Hard bound for the decoded PCM ring buffer (8 MiB).
MAX_RING_BYTES = 8 * 1024 * 1024
#: Producer prefill cap while paused (1 MiB, ~5 s), full cap while playing.
_PAUSED_RING_BYTES = 1024 * 1024
_BYTES_PER_FRAME = TARGET_CHANNELS * 2  # stereo int16
_CHUNK_FRAMES = 4800  # 0.1 s of stereo PCM per producer read
_MIN_FREE_BYTES = 4096
_SILENCE_SLACK_BYTES = 8192


def _sanitize_time_s(value: float) -> float:
    """Clamp non-finite or negative media times to ``0.0``."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return val


def compute_audio_time_s(
    anchor_media_time_s: float, processed_usecs: int, playing: bool
) -> float | None:
    """Pure A/V clock math: anchor + processed sink time while playing."""
    if not playing or processed_usecs < 0:
        return None
    return anchor_media_time_s + processed_usecs / 1_000_000.0


class _PcmRingBuffer:
    """Lock-protected bounded O(1) circular PCM byte ring."""

    def __init__(self, capacity: int = MAX_RING_BYTES) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._buf = bytearray(capacity)
        self._head = 0
        self._size = 0
        self._eof = False

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        with self._lock:
            return self._size

    @property
    def free_bytes(self) -> int:
        with self._lock:
            return self._capacity - self._size

    @property
    def is_eof(self) -> bool:
        with self._lock:
            return self._eof

    def push(self, data: bytes) -> int:
        """Append up to the free capacity; return accepted byte count."""
        with self._lock:
            room = self._capacity - self._size
            accepted = min(room, len(data))
            if accepted > 0:
                tail = (self._head + self._size) % self._capacity
                first = min(accepted, self._capacity - tail)
                self._buf[tail : tail + first] = data[:first]
                rem = accepted - first
                if rem > 0:
                    self._buf[0:rem] = data[first:accepted]
                self._size += accepted
            return accepted

    def pop(self, max_bytes: int) -> bytes:
        data, _ = self.pop_or_eof(max_bytes)
        return data

    def pop_or_eof(self, max_bytes: int) -> tuple[bytes, bool]:
        with self._lock:
            count = min(max_bytes, self._size)
            if count <= 0:
                return b"", self._eof
            first = min(count, self._capacity - self._head)
            if first == count:
                out = bytes(self._buf[self._head : self._head + count])
            else:
                out = bytes(self._buf[self._head :]) + bytes(self._buf[0 : count - first])
            self._head = (self._head + count) % self._capacity
            self._size -= count
            return out, self._eof

    def clear(self) -> None:
        with self._lock:
            self._head = 0
            self._size = 0
            self._eof = False

    def set_eof(self) -> None:
        with self._lock:
            self._eof = True


class _RingIODevice(QIODevice):
    """Non-blocking read-only device draining the PCM ring into the sink."""

    def __init__(self, ring: _PcmRingBuffer, parent: QObject | None = None) -> None:
        if parent is None:
            super().__init__()
        else:
            super().__init__(parent)
        self._ring = ring

    def isSequential(self) -> bool:
        return True

    def bytesAvailable(self) -> int:
        available = self._ring.size
        if available > 0:
            return available
        return 0 if self._ring.is_eof else _SILENCE_SLACK_BYTES

    def size(self) -> int:
        return self._ring.size

    def readData(self, maxlen: int) -> bytes:
        if maxlen <= 0:
            return b""
        data, is_eof = self._ring.pop_or_eof(maxlen)
        if len(data) < maxlen and not is_eof:
            # Producer is still filling (or seek gap): feed silence so the
            # sink clock keeps advancing in real time instead of stalling.
            data += b"\x00" * (maxlen - len(data))
        return data


class AudioPlayer(QObject):
    """QtMultimedia sink player fed by a producer-owned ``AudioTrackReader``.

    All public methods are called from the GUI thread and never block.
    ``play``/``seek`` return promptly; decoding happens on the producer
    thread. When no audio output device exists this is a silent no-op:
    ``play`` returns False and ``current_audio_time_s`` returns None.
    """

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        volume: float = 1.0,
        muted: bool = False,
    ) -> None:
        super().__init__(parent)
        self._ring = _PcmRingBuffer()
        self._device = _RingIODevice(self._ring, self)
        self._volume = self._clamp_volume(volume)
        self._muted = bool(muted)
        self._sink: QAudioSink | None = None
        self._init_sink()

        self._state_lock = threading.Lock()
        self._source_path: Path | None = None
        self._pending_seek_s: float | None = None
        self._has_audio_known: bool | None = None
        self._producer_thread: threading.Thread | None = None
        self._producer_threads: set[threading.Thread] = set()
        # Per-producer generation + stop event: a superseded producer can
        # never resurrect into a new source (its event is never cleared and
        # every generation check fails, so it discards work and exits).
        self._producer_generation = 0
        self._producer_stop: threading.Event | None = None
        self._producer_wake: threading.Event | None = None
        self._seek_epoch = 0
        self._playing = False
        self._sink_was_active = False
        self._anchor_media_time_s = 0.0
        self._closed = False

    # -- sink setup (GUI thread only) -------------------------------------

    def _init_sink(self) -> None:
        try:
            output = QMediaDevices.defaultAudioOutput()
            if output.isNull():
                return
            fmt = QAudioFormat()
            fmt.setSampleRate(TARGET_SAMPLE_RATE)
            fmt.setChannelCount(TARGET_CHANNELS)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if not fmt.isValid():
                return
            sink = QAudioSink(output, fmt, self)
            sink.setVolume(self.effective_volume)
            self._sink = sink
        except Exception:  # headless/CI: silent no-op, never crash, no spam
            logger.debug("audio: no usable output device; playback disabled", exc_info=True)
            self._sink = None

    @staticmethod
    def _clamp_volume(value: float) -> float:
        val = float(value)
        if not math.isfinite(val):
            return 0.0
        return max(0.0, min(1.0, val))

    # -- properties --------------------------------------------------------

    @property
    def is_headless(self) -> bool:
        """True when no sink could be created (silent no-op mode)."""
        return self._sink is None

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def volume(self) -> float:
        return self._volume

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def effective_volume(self) -> float:
        return 0.0 if self._muted else self._volume

    @property
    def anchor_media_time_s(self) -> float:
        return self._anchor_media_time_s

    @property
    def source_path(self) -> Path | None:
        return self._source_path

    @property
    def has_audio(self) -> bool:
        with self._state_lock:
            return self._has_audio_known is True

    @property
    def has_audio_known(self) -> bool:
        """True once the producer has determined whether audio exists."""
        with self._state_lock:
            return self._has_audio_known is not None

    @property
    def buffered_bytes(self) -> int:
        return self._ring.size

    @property
    def producer_alive(self) -> bool:
        return self.active_producer_count > 0

    @property
    def producer_generation(self) -> int:
        """Generation token of the current producer (monotonic)."""
        with self._state_lock:
            return self._producer_generation

    @property
    def active_producer_count(self) -> int:
        """Number of producer threads still alive (current + draining old)."""
        with self._state_lock:
            threads = list(self._producer_threads)
        return sum(1 for thread in threads if thread.is_alive())

    # -- source lifecycle --------------------------------------------------

    def load_source(self, path: str | Path) -> None:
        """Load a source clip; starts the dedicated producer thread.

        Any previous producer is invalidated with a fresh generation token
        and its own stop event (never cleared/shared): if its join times
        out it discards further work and exits instead of resurrecting
        into the new source, so exactly one generation owns the ring.
        """
        self.pause()
        self._stop_producer(join=False)
        self._closed = False
        self._ring.clear()
        src = Path(path)
        stop_event = threading.Event()
        wake_event = threading.Event()
        with self._state_lock:
            self._producer_generation += 1
            generation = self._producer_generation
            self._source_path = src
            self._pending_seek_s = None
            self._has_audio_known = None
            self._producer_stop = stop_event
            self._producer_wake = wake_event
        self._anchor_media_time_s = 0.0
        thread = threading.Thread(
            target=self._producer_loop,
            args=(src, generation, stop_event, wake_event),
            name="vmt-audio-producer",
            daemon=True,
        )
        with self._state_lock:
            self._producer_thread = thread
            self._producer_threads.add(thread)
        thread.start()

    def unload(self) -> None:
        """Stop playback and the producer thread; drop the source."""
        self.pause()
        self._stop_producer(join=False)
        self._ring.clear()
        with self._state_lock:
            self._source_path = None
            self._pending_seek_s = None
            self._has_audio_known = None
        self._anchor_media_time_s = 0.0

    def close(self) -> None:
        """Stop playback and join the producer thread (<= 0.5 s)."""
        self.pause()
        self._stop_producer()
        self._ring.clear()
        self._closed = True

    def shutdown(self) -> None:
        """Alias for :meth:`close` (window-shutdown teardown)."""
        self.close()

    def _invalidate_producer(
        self,
    ) -> tuple[threading.Thread | None, threading.Event | None, threading.Event | None]:
        """Bump the generation and detach the current producer's stop/wake events."""
        with self._state_lock:
            self._producer_generation += 1
            thread = self._producer_thread
            stop_event = self._producer_stop
            wake_event = self._producer_wake
            self._producer_thread = None
            self._producer_stop = None
            self._producer_wake = None
            return thread, stop_event, wake_event

    def _stop_producer(self, *, join: bool = True) -> None:
        thread, stop_event, wake_event = self._invalidate_producer()
        if stop_event is not None:
            stop_event.set()
        if wake_event is not None:
            wake_event.set()
        if join and thread is not None:
            # Bounded join (<= 0.5 s): on timeout the generation token has
            # already invalidated that producer, so it exits on its next
            # check without touching the ring or shared state again.
            thread.join(timeout=0.5)

    def _producer_is_current(self, generation: int, stop_event: threading.Event) -> bool:
        if stop_event.is_set():
            return False
        with self._state_lock:
            return generation == self._producer_generation

    def __enter__(self) -> AudioPlayer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    # -- transport (GUI thread, non-blocking) ------------------------------

    def play(self, start_time_s: float = 0.0) -> bool:
        """Start the sink anchored at ``start_time_s``; False if unavailable."""
        if self._closed or self._sink is None or self._source_path is None:
            return False
        with self._state_lock:
            if self._has_audio_known is False:
                return False
        start = _sanitize_time_s(start_time_s)
        self._anchor_media_time_s = start
        self._sink_was_active = False
        self._ring.clear()
        with self._state_lock:
            self._seek_epoch += 1
            self._pending_seek_s = start
            wake = self._producer_wake
        if wake is not None:
            wake.set()
        try:
            self._sink.stop()
            if not self._device.isOpen():
                self._device.open(QIODevice.OpenModeFlag.ReadOnly)
            self._sink.start(self._device)
        except Exception:
            logger.debug("audio: sink start failed", exc_info=True)
            self._playing = False
            return False
        self._playing = True
        return True

    def pause(self) -> None:
        self._playing = False
        self._sink_was_active = False
        if self._sink is not None:
            with contextlib.suppress(Exception):
                self._sink.stop()

    def stop(self) -> None:
        """Stop audible playback (same teardown as :meth:`pause`)."""
        self.pause()

    def seek(self, time_s: float) -> float:
        """Flush stale ring PCM, re-anchor, and restart the sink if playing."""
        target = _sanitize_time_s(time_s)
        self._anchor_media_time_s = target
        with self._state_lock:
            no_audio = self._has_audio_known is False
            if not no_audio:
                self._seek_epoch += 1
                if self._source_path is not None:
                    self._pending_seek_s = target
            wake = self._producer_wake
        if not no_audio:
            self._ring.clear()
            if wake is not None:
                wake.set()
        if self._playing and self._sink is not None:
            try:
                self._sink.stop()
                self._sink_was_active = False
                self._sink.start(self._device)
            except Exception:
                logger.debug("audio: sink restart on seek failed", exc_info=True)
                self._playing = False
        return target

    def set_volume(self, value: float) -> None:
        self._volume = self._clamp_volume(value)
        if self._sink is not None:
            with contextlib.suppress(Exception):
                self._sink.setVolume(self.effective_volume)

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._sink is not None:
            with contextlib.suppress(Exception):
                self._sink.setVolume(self.effective_volume)

    def current_audio_time_s(self) -> float | None:
        """Sink media time while playing, else None (wall-clock fallback).

        At EOF the sink goes Idle and ``processedUSecs`` freezes, which
        would pin the video playhead forever. Once the sink has been
        Active, Idle/Suspended (or a drained EOF ring) therefore returns
        None so playback falls back to the wall clock and can wrap its
        loop range. The startup transient (Idle before first Active) is
        guarded by ``_sink_was_active`` and still reports the anchor.
        """
        if not self._playing or self._sink is None:
            return None
        with self._state_lock:
            if self._has_audio_known is False:
                return None
        try:
            state = self._sink.state()
            processed = int(self._sink.processedUSecs())
        except Exception:
            return None
        # PySide6 stubs type state() as QtAudio.State while runtime returns
        # QAudio.State (a plain Enum); compare member names, which agree.
        if state.name == QAudio.State.ActiveState.name:
            self._sink_was_active = True
        elif self._sink_was_active and state.name in (
            QAudio.State.IdleState.name,
            QAudio.State.SuspendedState.name,
        ):
            return None
        if self._sink_was_active and self._ring.is_eof and self._ring.size == 0:
            return None
        return compute_audio_time_s(self._anchor_media_time_s, processed, self._playing)

    # -- producer thread (exclusively owns the reader; never touches Qt) ---

    def _producer_loop(
        self,
        path: Path,
        generation: int,
        stop_event: threading.Event,
        wake_event: threading.Event,
    ) -> None:
        reader: AudioTrackReader | None = None
        try:
            reader = AudioTrackReader(path)
            if not self._producer_is_current(generation, stop_event):
                return
            with self._state_lock:
                if generation == self._producer_generation:
                    self._has_audio_known = reader.has_audio
            if not reader.has_audio:
                self._ring.set_eof()
                return
            while self._producer_is_current(generation, stop_event):
                wake_event.clear()
                with self._state_lock:
                    if generation != self._producer_generation:
                        return
                    pending = self._pending_seek_s
                    self._pending_seek_s = None
                    epoch = self._seek_epoch
                if pending is not None:
                    if not self._producer_is_current(generation, stop_event):
                        return
                    reader.seek(pending)
                    self._ring.clear()
                cap = MAX_RING_BYTES if self._playing else _PAUSED_RING_BYTES
                free = cap - self._ring.size
                if free < _MIN_FREE_BYTES:
                    wake_event.wait(0.05)
                    continue
                frames = min(_CHUNK_FRAMES, free // _BYTES_PER_FRAME)
                pcm = reader.read_pcm(frames)
                if not self._producer_is_current(generation, stop_event):
                    return  # superseded mid-read: discard, never push
                with self._state_lock:
                    if epoch != self._seek_epoch:
                        continue  # seek arrived mid-read: discard stale PCM
                if pcm.shape[0] == 0:
                    self._ring.set_eof()
                    wake_event.wait(0.05)
                    continue
                self._ring.push(pcm.tobytes())
        except Exception:
            # The reader already degrades corrupt input to no-audio; any
            # residual failure simply ends the producer (silent fallback).
            logger.debug("audio: producer stopped", exc_info=True)
            with self._state_lock:
                if generation == self._producer_generation and self._source_path == path:
                    self._has_audio_known = False
        finally:
            with self._state_lock:
                self._producer_threads.discard(threading.current_thread())
            if reader is not None:
                reader.close()
