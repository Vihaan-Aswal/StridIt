"""Benchmark P-01 proxy candidates on C9 (1080p) and C10 (4K) (M1-05, NFR-P3, NFR-D1).

Compares:
  (a)  ram_only: direct PyAV source decode + INTER_AREA resize + byte-budgeted LRU FrameCache
  (b1) proxy_allintra_x264: short-lived 720p all-intra libx264 (-g 1) file + PyAV + FrameCache
  (b2) proxy_mjpeg: short-lived 720p MJPEG (-q:v 4) file + PyAV + FrameCache

Measures proxy generation time, disk usage (and 1-min projection vs 500 MB NFR-D1),
1000-request sequential drag latency, 1000-request random jump latency, and
50-request cold-miss decode latency (median and p95, target <= 33 ms NFR-P3).
"""

from __future__ import annotations

import logging
import math
import random
import shutil
import statistics
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vmt.pipeline.cache import FrameCache
from vmt.pipeline.decoder import FrameDecoder
from vmt.pipeline.sourceinfo import SourceInfo, probe_source

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("bench_proxy_p01")

CLIPS: list[tuple[str, Path]] = [
    ("C9_1080p", Path(r"D:\Video Masking Project Downloads\footage\clips\C9_person_1080p.mp4")),
    ("C10_4K", Path(r"D:\Video Masking Project Downloads\footage\clips\C10_4k.mp4")),
]
TEMP_DIR = Path(r"D:\Video Masking Project Downloads\temp\p01_bench")
CACHE_CAP_BYTES = 64 * 1024 * 1024  # 64 MiB (~23 720p RGB24 frames)


def _even_proxy_dims(display_w: int, display_h: int, max_h: int = 720) -> tuple[int, int]:
    if display_h <= max_h:
        w = max(2, display_w - (display_w % 2))
        h = max(2, display_h - (display_h % 2))
        return w, h
    scale = max_h / float(display_h)
    w = max(2, int(round(display_w * scale / 2.0)) * 2)
    h = max(2, int(round(max_h / 2.0)) * 2)
    return w, h


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


def _make_sequential_drag(frame_count: int, n_reqs: int = 1000) -> list[int]:
    """Generate 1000 back-and-forth slider-drag frame indices."""
    seq: list[int] = []
    idx = 0
    step = 1
    for _ in range(n_reqs):
        seq.append(idx)
        if frame_count > 1:
            if idx + step >= frame_count or idx + step < 0:
                step = -step
            idx += step
    return seq


def _make_random_jumps(frame_count: int, n_reqs: int = 1000, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(frame_count) for _ in range(n_reqs)]


def _generate_proxy_file(
    src: Path,
    dst: Path,
    pw: int,
    ph: int,
    codec_args: list[str],
) -> tuple[float, int]:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-an",
        "-fps_mode",
        "passthrough",
        "-vf",
        f"scale={pw}:{ph}:flags=area",
        *codec_args,
        str(dst),
    ]
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    gen_s = time.perf_counter() - t0
    size_bytes = dst.stat().st_size
    return gen_s, size_bytes


def _measure_pattern(
    indices: list[int],
    fetch_fn: Callable[[int], NDArray[np.uint8]],
    cache: FrameCache[int] | None,
) -> tuple[float, float, float, float]:
    times_ms: list[float] = []
    for idx in indices:
        t0 = time.perf_counter()
        if cache is not None:
            frame = cache.get(idx)
            if frame is None:
                frame = fetch_fn(idx)
                cache.put(idx, frame)
        else:
            _ = fetch_fn(idx)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    med = statistics.median(times_ms)
    p95 = _percentile(times_ms, 0.95)
    mx = max(times_ms)
    hit_pct = 0.0
    if cache is not None:
        st = cache.stats()
        total = st.hits + st.misses
        hit_pct = (100.0 * st.hits / total) if total > 0 else 0.0
    return med, p95, mx, hit_pct


def _bench_candidate(
    name: str,
    info: SourceInfo,
    fetch_fn: Callable[[int], NDArray[np.uint8]],
    gen_s: float,
    size_bytes: int,
    seq_indices: list[int],
    rand_indices: list[int],
    cold_indices: list[int],
) -> None:
    # 3 warm-up frames discarded
    for w_idx in range(min(3, info.frame_count)):
        _ = fetch_fn(w_idx)

    seq_cache: FrameCache[int] = FrameCache(max_bytes=CACHE_CAP_BYTES)
    seq_med, seq_p95, seq_max, seq_hit = _measure_pattern(seq_indices, fetch_fn, seq_cache)

    rand_cache: FrameCache[int] = FrameCache(max_bytes=CACHE_CAP_BYTES)
    rand_med, rand_p95, rand_max, rand_hit = _measure_pattern(rand_indices, fetch_fn, rand_cache)

    cold_med, cold_p95, cold_max, _ = _measure_pattern(cold_indices, fetch_fn, None)

    size_mb = size_bytes / (1024 * 1024)
    mb_per_min = (size_mb / info.duration_s * 60.0) if info.duration_s > 0 else 0.0
    logger.info(
        "  [%s] gen=%.2fs size=%.2fMB (%.1f MB/min) | "
        "seq1000 med=%.2fms p95=%.2fms max=%.2fms hit=%.1f%% | "
        "rand1000 med=%.2fms p95=%.2fms max=%.2fms hit=%.1f%% | "
        "cold50 med=%.2fms p95=%.2fms max=%.2fms",
        name,
        gen_s,
        size_mb,
        mb_per_min,
        seq_med,
        seq_p95,
        seq_max,
        seq_hit,
        rand_med,
        rand_p95,
        rand_max,
        rand_hit,
        cold_med,
        cold_p95,
        cold_max,
    )


def main() -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for label, clip in CLIPS:
            if not clip.exists():
                logger.info("SKIP %s (missing %s)", label, clip)
                continue
            info = probe_source(clip)
            pw, ph = _even_proxy_dims(info.display_w, info.display_h, max_h=720)
            seq_indices = _make_sequential_drag(info.frame_count, 1000)
            rand_indices = _make_random_jumps(info.frame_count, 1000, seed=42)
            cold_indices = _make_random_jumps(info.frame_count, 50, seed=99)

            logger.info(
                "%s (%dx%d -> proxy %dx%d, frames=%d, dur=%.2fs):",
                label,
                info.display_w,
                info.display_h,
                pw,
                ph,
                info.frame_count,
                info.duration_s,
            )

            # (a) RAM-only LRU over PyAV source decode
            with FrameDecoder(clip, source_info=info) as src_dec:

                def fetch_ram(
                    idx: int,
                    dec: FrameDecoder = src_dec,
                    tw: int = pw,
                    th: int = ph,
                ) -> NDArray[np.uint8]:
                    full = dec.decode_frame(idx)
                    if full.shape[1] == tw and full.shape[0] == th:
                        return full
                    resized = cv2.resize(full, (tw, th), interpolation=cv2.INTER_AREA)
                    return np.ascontiguousarray(resized, dtype=np.uint8)

                _bench_candidate(
                    "ram_only",
                    info,
                    fetch_ram,
                    0.0,
                    0,
                    seq_indices,
                    rand_indices,
                    cold_indices,
                )

            # (b1) Short-lived all-intra H.264 proxy file
            x264_path = TEMP_DIR / f"{label}_allintra.mp4"
            gen_s, size_b = _generate_proxy_file(
                clip,
                x264_path,
                pw,
                ph,
                [
                    "-c:v",
                    "libx264",
                    "-g",
                    "1",
                    "-keyint_min",
                    "1",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                ],
            )
            with FrameDecoder(x264_path) as x264_dec:
                _bench_candidate(
                    "proxy_allintra_x264",
                    info,
                    x264_dec.decode_frame,
                    gen_s,
                    size_b,
                    seq_indices,
                    rand_indices,
                    cold_indices,
                )

            # (b2) Short-lived MJPEG proxy file
            mjpeg_path = TEMP_DIR / f"{label}_mjpeg.mov"
            gen_s, size_b = _generate_proxy_file(
                clip,
                mjpeg_path,
                pw,
                ph,
                ["-c:v", "mjpeg", "-q:v", "4"],
            )
            with FrameDecoder(mjpeg_path) as mjpeg_dec:
                _bench_candidate(
                    "proxy_mjpeg",
                    info,
                    mjpeg_dec.decode_frame,
                    gen_s,
                    size_b,
                    seq_indices,
                    rand_indices,
                    cold_indices,
                )
    finally:
        shutil.rmtree(TEMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
