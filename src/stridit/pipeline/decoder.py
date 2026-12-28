"""Frame-accurate full-resolution video decoder using PyAV (M1-03, M1-04, P-02, T-F05, D-09)."""

from __future__ import annotations

import logging
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.core.errors import BadInputError
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, find_executable, windows_creationflags
from stridit.pipeline.sourceinfo import SourceInfo, probe_source
from stridit.pipeline.timing import FrameIndex, build_frame_index

logger = logging.getLogger(__name__)


def _apply_rotation(rgb: NDArray[np.uint8], rotation: int) -> NDArray[np.uint8]:
    """Rotate decoded coded-size RGB24 array to match displayed orientation (docs/05 §1 & §5)."""
    norm = rotation % 360
    if norm == 0:
        return rgb
    if norm == 90:
        return np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE), dtype=np.uint8)
    if norm == 180:
        return np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_180), dtype=np.uint8)
    if norm == 270:
        return np.ascontiguousarray(cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE), dtype=np.uint8)
    return rgb


def benchmark_decode_backend(path: str | Path, *, sample_frames: int = 24) -> dict[str, float]:
    """Quick CPU vs CUDA hardware-decode benchmark hook (docs/05 §2, D-09).

    Returns a mapping of backend name (``"cpu"``, ``"cuda"``) to measured fps.
    CPU remains the default per D-09 unless a heavy codec benefits from hwaccel.
    """
    exe = find_executable("ffmpeg")
    path_arg = ffmpeg_path_arg(path)
    results: dict[str, float] = {}
    for label, extra in (("cpu", []), ("cuda", ["-hwaccel", "cuda"])):
        t0 = time.perf_counter()
        res = subprocess.run(
            [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                *extra,
                "-i",
                path_arg,
                "-frames:v",
                str(sample_frames),
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            creationflags=windows_creationflags(),
        )
        dt = time.perf_counter() - t0
        results[label] = (sample_frames / dt) if (res.returncode == 0 and dt > 0.0) else 0.0
    return results


class FrameDecoder:
    """Context-managed frame-accurate RGB24 decoder backed by PyAV (P-02, T-F05).

    Always decodes on CPU by default (D-09), auto-rotates to displayed dimensions
    (D-19), and seeks by exact packet PTS from ``FrameIndex`` (FR-M07).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        source_info: SourceInfo | None = None,
        frame_index: FrameIndex | None = None,
    ) -> None:
        self.path = Path(path)
        self.source_info = source_info if source_info is not None else probe_source(self.path)
        self.frame_index = (
            frame_index
            if frame_index is not None
            else build_frame_index(self.path, source_info=self.source_info)
        )
        self._container: Any = None
        self._stream: Any = None
        self._decode_iter: Iterator[Any] | None = None
        self._last_index: int | None = None

    def open(self) -> FrameDecoder:
        if self._container is not None:
            return self
        path_arg = ffmpeg_path_arg(self.path)
        container = av.open(path_arg)
        if not container.streams.video:
            container.close()
            raise BadInputError(f"No video stream found in '{self.path.name}'.")
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        self._container = container
        self._stream = stream
        self._decode_iter = None
        self._last_index = None
        return self

    def close(self) -> None:
        self._decode_iter = None
        self._last_index = None
        if self._container is not None:
            self._container.close()
            self._container = None
            self._stream = None

    def __enter__(self) -> FrameDecoder:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def decode_frame(self, index: int) -> NDArray[np.uint8]:
        """Decode exact 0-based frame ``index`` as contiguous RGB24 ``(H, W, 3)``."""
        if self._container is None or self._stream is None:
            self.open()
        entry = self.frame_index.frame_at(index)

        kf = self.frame_index.nearest_preceding_keyframe(index)

        # Sequential & intra-GOP forward-skip fast-path: avoid rewinding to the
        # preceding keyframe when advancing the active decode iterator is cheaper.
        if (
            self._decode_iter is not None
            and self._last_index is not None
            and self._last_index < index
            and (index == self._last_index + 1 or (index - self._last_index) <= (index - kf.index))
        ):
            steps = index - self._last_index
            try:
                frame = None
                for _ in range(steps):
                    frame = next(self._decode_iter)
                if frame is not None and (entry.pts is None or frame.pts == entry.pts):
                    self._last_index = index
                    rgb_seq: NDArray[np.uint8] = frame.to_ndarray(format="rgb24")
                    return _apply_rotation(rgb_seq, self.source_info.rotation)
            except StopIteration:
                pass
            self._decode_iter = None
            self._last_index = None

        if entry.pts is not None and kf.pts is not None:
            cand_kf = kf
            for _ in range(2):
                self._container.seek(
                    cand_kf.pts, stream=self._stream, backward=True, any_frame=False
                )
                decode_iter = iter(self._container.decode(self._stream))
                for frame in decode_iter:
                    if frame.pts == entry.pts:
                        self._decode_iter = decode_iter
                        self._last_index = index
                        rgb: NDArray[np.uint8] = frame.to_ndarray(format="rgb24")
                        return _apply_rotation(rgb, self.source_info.rotation)
                    if frame.pts is not None and frame.pts > entry.pts:
                        break
                if cand_kf.index <= 0:
                    break
                prev_kf = self.frame_index.nearest_preceding_keyframe(cand_kf.index - 1)
                if prev_kf.index == cand_kf.index or prev_kf.pts is None:
                    break
                cand_kf = prev_kf

        # Exact fallback: seek to stream start and count decoded frames
        self._container.seek(0, stream=self._stream, backward=True, any_frame=False)
        decode_iter = iter(self._container.decode(self._stream))
        for cur_idx, frame in enumerate(decode_iter):
            if entry.pts is not None and frame.pts == entry.pts:
                self._decode_iter = decode_iter
                self._last_index = index
                rgb_fb: NDArray[np.uint8] = frame.to_ndarray(format="rgb24")
                return _apply_rotation(rgb_fb, self.source_info.rotation)
            if entry.pts is None and cur_idx == index:
                self._decode_iter = decode_iter
                self._last_index = index
                rgb_idx: NDArray[np.uint8] = frame.to_ndarray(format="rgb24")
                return _apply_rotation(rgb_idx, self.source_info.rotation)

        self._decode_iter = None
        self._last_index = None
        raise BadInputError(f"Failed to decode frame {index} from '{self.path.name}'.")

    def iter_frames(
        self, start: int = 0, end: int | None = None
    ) -> Iterator[tuple[int, NDArray[np.uint8]]]:
        """Yield ``(index, rgb24_frame)`` sequentially for ``[start, end)``."""
        total = self.frame_index.frame_count
        stop = total if end is None else min(end, total)
        if start < 0 or start > stop:
            raise BadInputError(f"Invalid frame range [{start}, {stop}).")
        for idx in range(start, stop):
            yield idx, self.decode_frame(idx)
