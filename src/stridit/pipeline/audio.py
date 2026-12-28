"""Bounded-memory PyAV audio decoder for viewer playback (P12, FR-M04).

Pure Python + ``av`` + ``numpy``: zero PySide6/torch/workers imports. The
source file is opened read-only (``FR-M04``) through a dedicated
``av.Container`` owned exclusively by this reader.

Thread ownership: an ``AudioTrackReader`` (and its container) is strictly
single-thread owned. Exactly one thread may call its methods at a time and
the container must never be shared; Stage 2B dedicates one producer thread.
No internal locking is provided, by design.

Distinct from ``pipeline.sourceinfo.AudioStreamInfo`` (the ffprobe summary):
this module's ``AudioStreamInfo`` describes the selected source audio stream
for playback, where :meth:`AudioTrackReader.read_pcm` always returns
resampled stereo ``int16`` at 48000 Hz regardless of the source values.
"""

from __future__ import annotations

import collections
import contextlib
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import av
import numpy as np
from numpy.typing import NDArray

from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 48000
TARGET_CHANNELS = 2
#: Largest single ``read_pcm`` request accepted (10 s of stereo int16).
MAX_READ_FRAMES = TARGET_SAMPLE_RATE * 10
#: Hard RAM bound: one max-size read (480000 frames * 2 ch * 2 B = 1.92 MB)
#: plus one decoded AAC-class frame and resampler tail, far below 64 MiB.
MAX_BUFFER_BYTES = 64 * 1024 * 1024

_EMPTY_PCM: NDArray[np.int16] = np.empty((0, TARGET_CHANNELS), dtype=np.int16)


@dataclass(frozen=True)
class AudioStreamInfo:
    """Selected source audio stream summary (P12).

    ``sample_rate``/``channels``/``codec_name`` describe the *source* stream;
    decoded PCM is always normalized to 48000 Hz stereo int16. When
    ``has_audio`` is False (video-only, corrupt, or unreadable source) the
    remaining fields are ``0``/``0``/``0.0``/``""``.
    """

    has_audio: bool
    sample_rate: int
    channels: int
    duration_s: float
    codec_name: str


class AudioTrackReader:
    """Chunked, seekable, bounded-memory PCM reader over one audio stream.

    Opens the source read-only with its own dedicated ``av.Container``
    (single-thread owned, see module docstring). Video-only, corrupt, or
    otherwise unreadable sources never raise: ``info.has_audio`` is False
    and reads return an empty ``(0, 2)`` int16 array. ``read_pcm`` returns
    interleaved stereo int16 samples with shape ``(frames, 2)``.
    """

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._container: Any = None
        self._stream: Any = None
        self._resampler: Any = None
        self._decode_iter: Any = None
        self._pending_chunks: collections.deque[NDArray[np.int16]] = collections.deque()
        self._pending_offset = 0
        self._pending_frames = 0
        self._info = AudioStreamInfo(False, 0, 0, 0.0, "")
        self._closed = False
        self._eof = False
        self._next_out_s = 0.0
        self._decode_cursor_s: float | None = None
        self._discard_until_s = 0.0
        self._stream_tb = 0.0
        self._stream_start_s = 0.0
        self.open()

    @property
    def info(self) -> AudioStreamInfo:
        """Summary of the selected source audio stream."""
        return self._info

    @property
    def has_audio(self) -> bool:
        """Whether a decodable audio stream was found."""
        return self._info.has_audio

    @property
    def position_s(self) -> float:
        """Media time (seconds from stream start) of the next unread sample."""
        return self._next_out_s

    def open(self) -> AudioTrackReader:
        """Open the dedicated container read-only; idempotent after close."""
        if self._closed or self._container is not None:
            return self
        container: Any = None
        try:
            container = av.open(ffmpeg_path_arg(self._path), mode="r")
            if not container.streams.audio:
                container.close()
                return self
            stream = container.streams.audio[0]
            codec = stream.codec_context
            time_base = float(stream.time_base) if stream.time_base else 0.0
            if codec is None or not codec.sample_rate or not codec.channels or time_base <= 0.0:
                container.close()
                return self
            stream.thread_type = "AUTO"
            self._stream_tb = time_base
            self._stream_start_s = float(stream.start_time or 0) * time_base
            duration_s = 0.0
            if stream.duration:
                duration_s = float(stream.duration) * time_base
            elif container.duration:
                duration_s = float(container.duration) / 1_000_000.0
            self._container = container
            self._stream = stream
            self._resampler = av.AudioResampler(
                format="s16", layout="stereo", rate=TARGET_SAMPLE_RATE
            )
            self._decode_iter = iter(container.decode(stream))
            self._info = AudioStreamInfo(
                True,
                int(codec.sample_rate),
                int(codec.channels),
                max(duration_s, 0.0),
                str(codec.name or ""),
            )
        except Exception as exc:  # never crash on video-only/corrupt input
            logger.warning("audio: cannot open audio stream in %s: %s", self._path.name, exc)
            if container is not None:
                with contextlib.suppress(Exception):
                    container.close()
            self._container = None
            self._stream = None
            self._resampler = None
            self._decode_iter = None
            self._info = AudioStreamInfo(False, 0, 0, 0.0, "")
        return self

    def close(self) -> None:
        """Close the container and drop buffered PCM; idempotent, terminal."""
        self._closed = True
        self._decode_iter = None
        self._clear_pending()
        if self._container is not None:
            try:
                self._container.close()
            except Exception:  # noqa: BLE001 - close must never raise
                logger.debug("audio: container close failed", exc_info=True)
            self._container = None
        self._stream = None
        self._resampler = None

    def __enter__(self) -> AudioTrackReader:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def seek(self, time_s: float) -> float:
        """Seek to ``time_s`` seconds from stream start; return clamped target.

        Sample-accurate at 48000 Hz: decoded samples before the target
        (container seeks land on the nearest packet) are discarded.
        No-op returning ``0.0`` when there is no audio.
        """
        if not self._info.has_audio or self._container is None or self._stream is None:
            return 0.0
        val = float(time_s)
        if math.isnan(val) or val <= 0.0:
            target = 0.0
        elif math.isinf(val):
            target = self._info.duration_s if self._info.duration_s > 0.0 else 0.0
        else:
            target = min(val, self._info.duration_s) if self._info.duration_s > 0.0 else val
        self._clear_pending()
        self._eof = False
        self._discard_until_s = target
        self._decode_cursor_s = None
        self._next_out_s = target
        self._resampler = av.AudioResampler(format="s16", layout="stereo", rate=TARGET_SAMPLE_RATE)
        try:
            start_pts = int(self._stream.start_time or 0)
            offset = start_pts + int(round(target / self._stream_tb))
            self._container.seek(offset, stream=self._stream, backward=True, any_frame=False)
            self._decode_iter = iter(self._container.decode(self._stream))
        except Exception as exc:  # seek past EOF/corrupt packets must not crash
            logger.warning("audio: seek to %.3fs failed: %s", target, exc)
            self._decode_iter = None
            self._eof = True
        return target

    def _clear_pending(self) -> None:
        self._pending_chunks.clear()
        self._pending_offset = 0
        self._pending_frames = 0

    def read_pcm(self, max_frames: int) -> NDArray[np.int16]:
        """Return up to ``max_frames`` frames of interleaved stereo int16 PCM.

        Shape is ``(frames, 2)`` at 48000 Hz; fewer frames (possibly zero)
        are returned at EOF or when the source has no usable audio.
        ``max_frames`` must be within ``1..MAX_READ_FRAMES`` (RAM bound).
        """
        if isinstance(max_frames, bool) or not isinstance(max_frames, int):
            raise ValueError(f"max_frames must be an int, got {max_frames!r}")
        if not 1 <= max_frames <= MAX_READ_FRAMES:
            raise ValueError(f"max_frames must be within 1..{MAX_READ_FRAMES}, got {max_frames}")
        if not self._info.has_audio or self._container is None:
            return _EMPTY_PCM.copy()
        while self._pending_frames < max_frames and not self._eof:
            if not self._fill_one_chunk():
                break
        count = min(max_frames, self._pending_frames)
        if count == 0:
            return _EMPTY_PCM.copy()
        pieces: list[NDArray[np.int16]] = []
        remaining = count
        while remaining > 0 and self._pending_chunks:
            head = self._pending_chunks[0]
            avail = head.shape[0] - self._pending_offset
            take = min(remaining, avail)
            pieces.append(head[self._pending_offset : self._pending_offset + take])
            self._pending_offset += take
            remaining -= take
            if self._pending_offset >= head.shape[0]:
                self._pending_chunks.popleft()
                self._pending_offset = 0
        self._pending_frames -= count
        out = (
            np.ascontiguousarray(pieces[0])
            if len(pieces) == 1
            else np.ascontiguousarray(np.concatenate(pieces, axis=0))
        )
        self._next_out_s += count / TARGET_SAMPLE_RATE
        return out

    def _append_chunk(self, chunk: NDArray[np.int16], start_s: float) -> None:
        """Append one interleaved chunk, trimming samples before a seek target."""
        end_s = start_s + chunk.shape[0] / TARGET_SAMPLE_RATE
        if end_s <= self._discard_until_s + 1e-9:
            if self._pending_frames == 0:
                self._next_out_s = end_s
            return
        if start_s < self._discard_until_s:
            skip = int(round((self._discard_until_s - start_s) * TARGET_SAMPLE_RATE))
            chunk = chunk[skip:]
            start_s = self._discard_until_s
            if chunk.shape[0] == 0:
                return
        if self._pending_frames == 0:
            self._next_out_s = start_s
        self._pending_chunks.append(chunk)
        self._pending_frames += int(chunk.shape[0])

    def _consume_resampled(self, frames: Any, raw_pts_s: float | None) -> bool:
        """Append resampled ``frames`` to the pending buffer; True if any kept."""
        produced = False
        for frame in frames:
            raw: NDArray[np.int16] = np.asarray(frame.to_ndarray(), dtype=np.int16)
            if raw.ndim != 2 or raw.shape[1] == 0:
                continue
            if (
                raw.shape[0] == 1
                and raw.shape[1] % TARGET_CHANNELS == 0
                and not frame.format.is_planar
            ):
                interleaved = np.ascontiguousarray(raw.reshape(-1, TARGET_CHANNELS))
            elif raw.shape[0] == 1:
                interleaved = np.ascontiguousarray(np.repeat(raw.T, TARGET_CHANNELS, axis=1))
            elif raw.shape[0] >= TARGET_CHANNELS:
                interleaved = np.ascontiguousarray(raw[:TARGET_CHANNELS].T)
            else:
                continue
            if self._decode_cursor_s is None:
                self._decode_cursor_s = raw_pts_s if raw_pts_s is not None else self._next_out_s
            start_s = self._decode_cursor_s
            before = self._pending_frames
            self._append_chunk(interleaved, start_s)
            produced = produced or self._pending_frames > before
            self._decode_cursor_s = start_s + interleaved.shape[0] / TARGET_SAMPLE_RATE
        return produced

    def _fill_one_chunk(self) -> bool:
        """Decode+resample source frames into pending until one is kept.

        Returns False only when drained at EOF (or on decode failure, which
        degrades to EOF). Whole source frames falling before a seek target
        are skipped by looping, never by recursion.
        """
        if self._decode_iter is None or self._resampler is None:
            self._eof = True
            return False
        while True:
            try:
                raw = next(self._decode_iter)
            except StopIteration:
                self._eof = True
                try:
                    tail = self._resampler.resample(None)
                except Exception as exc:  # corrupt tail must not crash playback
                    logger.warning("audio: resampler flush failed: %s", exc)
                    return False
                return self._consume_resampled(tail, None)
            except Exception as exc:  # corrupt mid-stream packets: degrade to EOF
                logger.warning("audio: decode failed, treating as EOF: %s", exc)
                self._eof = True
                return False
            raw_pts_s: float | None = None
            if raw.pts is not None:
                raw_pts_s = float(raw.pts) * self._stream_tb - self._stream_start_s
                if self._decode_cursor_s is not None and raw_pts_s < self._decode_cursor_s:
                    # Non-monotonic packet after a seek: trust the packet PTS.
                    self._decode_cursor_s = raw_pts_s
            try:
                frames = self._resampler.resample(raw)
            except Exception as exc:
                logger.warning("audio: resample failed, treating as EOF: %s", exc)
                self._eof = True
                return False
            if self._consume_resampled(frames, raw_pts_s):
                return True
            # Whole source frame fell before a seek target: pull the next one.
