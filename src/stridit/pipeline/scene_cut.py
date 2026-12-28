"""Lightweight scene-cut detection on decoded/proxy RGB frames (M3-08, P-14).

Detects hard cuts via downsampled HSV histogram correlation distance and mean
absolute luma difference so tracking can warn the user and mark cut boundaries
on the timeline.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg

logger = logging.getLogger(__name__)

DEFAULT_HIST_THRESHOLD = 0.55
DEFAULT_LUMA_THRESHOLD = 0.15
DEFAULT_STRONG_HIST_THRESHOLD = 0.75


@dataclass(frozen=True)
class SceneCutResult:
    """Summary of detected scene-cut frame indices (0-based)."""

    cuts: tuple[int, ...]
    max_hist_dist: float
    max_luma_diff: float
    frames_analyzed: int


def _prep_thumb(rgb: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    small = (
        rgb
        if rgb.shape[0] == 90 and rgb.shape[1] == 160
        else cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    gray = np.asarray(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), dtype=np.uint8)
    return gray, hist.astype(np.float32)


def frame_cut_score(
    prev_rgb: NDArray[np.uint8],
    curr_rgb: NDArray[np.uint8],
) -> tuple[float, float]:
    """Return ``(hist_dist, luma_diff)`` between two RGB24 frames."""
    g1, h1 = _prep_thumb(prev_rgb)
    g2, h2 = _prep_thumb(curr_rgb)
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    hist_dist = max(0.0, min(2.0, 1.0 - corr))
    luma_diff = float(cv2.absdiff(g2, g1).mean()) / 255.0
    return hist_dist, luma_diff


def detect_scene_cuts(
    frames: Iterable[NDArray[np.uint8]],
    *,
    hist_threshold: float = DEFAULT_HIST_THRESHOLD,
    luma_threshold: float = DEFAULT_LUMA_THRESHOLD,
    strong_hist_threshold: float = DEFAULT_STRONG_HIST_THRESHOLD,
) -> SceneCutResult:
    """Detect hard scene cuts across a stream of RGB24 frames."""
    cuts: list[int] = []
    max_hist = 0.0
    max_luma = 0.0
    prev_gray: NDArray[np.uint8] | None = None
    prev_hist: NDArray[np.float32] | None = None
    count = 0

    for idx, rgb in enumerate(frames):
        count += 1
        gray, hist = _prep_thumb(rgb)
        if prev_gray is not None and prev_hist is not None:
            corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            hist_dist = max(0.0, min(2.0, 1.0 - corr))
            luma_diff = float(cv2.absdiff(gray, prev_gray).mean()) / 255.0
            max_hist = max(max_hist, hist_dist)
            max_luma = max(max_luma, luma_diff)
            if hist_dist >= strong_hist_threshold or (
                hist_dist >= hist_threshold and luma_diff >= luma_threshold
            ):
                cuts.append(idx)
        prev_gray = gray
        prev_hist = hist

    return SceneCutResult(
        cuts=tuple(cuts),
        max_hist_dist=max_hist,
        max_luma_diff=max_luma,
        frames_analyzed=count,
    )


def detect_scene_cuts_in_video(
    path: str | Path,
    *,
    max_frames: int | None = None,
    hist_threshold: float = DEFAULT_HIST_THRESHOLD,
    luma_threshold: float = DEFAULT_LUMA_THRESHOLD,
    strong_hist_threshold: float = DEFAULT_STRONG_HIST_THRESHOLD,
) -> SceneCutResult:
    """Decode ``path`` sequentially with PyAV and detect hard scene cuts."""
    with av.open(ffmpeg_path_arg(path)) as container:
        if not container.streams.video:
            return SceneCutResult(cuts=(), max_hist_dist=0.0, max_luma_diff=0.0, frames_analyzed=0)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"

        def _iter_rgb() -> Iterable[NDArray[np.uint8]]:
            for idx, frame in enumerate(container.decode(stream)):
                if max_frames is not None and idx >= max_frames:
                    break
                arr = np.asarray(
                    frame.reformat(width=160, height=90, format="rgb24").to_ndarray(),
                    dtype=np.uint8,
                )
                yield arr

        return detect_scene_cuts(
            _iter_rgb(),
            hist_threshold=hist_threshold,
            luma_threshold=luma_threshold,
            strong_hist_threshold=strong_hist_threshold,
        )
