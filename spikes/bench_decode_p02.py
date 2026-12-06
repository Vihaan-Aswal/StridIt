"""Benchmark PyAV vs FFmpeg CLI for frame-accurate seek and decode (M1-03, P-02, T-F05)."""

from __future__ import annotations

import hashlib
import logging
import random
import statistics
import subprocess
import time
from pathlib import Path

import av

from vmt.pipeline.sourceinfo import probe_source
from vmt.pipeline.timing import build_frame_index

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("bench_decode_p02")

CLIPS = [
    ("C9_1080p", Path(r"D:\Video Masking Project Downloads\footage\clips\C9_person_1080p.mp4")),
    ("C10_4K", Path(r"D:\Video Masking Project Downloads\footage\clips\C10_4k.mp4")),
]


def _ref_md5(path: Path, frame_idx: int) -> str:
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"select=eq(n\\,{frame_idx})",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip().removeprefix("MD5=").strip().lower()


def _decode_ffmpeg_cli(path: Path, frame_idx: int, w: int, h: int) -> bytes:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vf",
        f"select=eq(n\\,{frame_idx})",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    expected = w * h * 3
    if len(res.stdout) != expected:
        raise RuntimeError(f"Expected {expected} bytes, got {len(res.stdout)}")
    return res.stdout


def _decode_pyav(
    container: av.container.InputContainer,
    stream: av.video.stream.VideoStream,
    target_pts: int,
    kf_pts: int,
) -> bytes:
    container.seek(kf_pts, stream=stream, backward=True, any_frame=False)
    for frame in container.decode(stream):
        if frame.pts == target_pts:
            arr = frame.to_ndarray(format="rgb24")
            return bytes(arr.tobytes())
        if frame.pts is not None and frame.pts > target_pts:
            break
    # Fallback: seek to 0 and scan
    container.seek(0, stream=stream, backward=True, any_frame=False)
    for frame in container.decode(stream):
        if frame.pts == target_pts:
            arr = frame.to_ndarray(format="rgb24")
            return bytes(arr.tobytes())
    raise RuntimeError(f"PyAV failed to decode frame at pts={target_pts}")


def main() -> None:
    rng = random.Random(42)
    for label, clip in CLIPS:
        if not clip.exists():
            logger.info("SKIP %s (missing %s)", label, clip)
            continue
        info = probe_source(clip)
        idx = build_frame_index(clip, source_info=info)
        sample_count = min(20, idx.frame_count)
        indices = sorted(rng.sample(range(idx.frame_count), sample_count))

        # Reference MD5s
        refs = {i: _ref_md5(clip, i) for i in indices}

        # 1. PyAV
        pyav_times: list[float] = []
        pyav_matches = 0
        with av.open(str(clip)) as container:
            vstream = container.streams.video[0]
            vstream.thread_type = "AUTO"
            for i in indices:
                entry = idx.frame_at(i)
                kf = idx.nearest_preceding_keyframe(i)
                assert entry.pts is not None and kf.pts is not None
                t0 = time.perf_counter()
                raw = _decode_pyav(container, vstream, entry.pts, kf.pts)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                pyav_times.append(dt_ms)
                if hashlib.md5(raw).hexdigest() == refs[i]:
                    pyav_matches += 1

        # 2. FFmpeg CLI (frame-accurate select)
        cli_times: list[float] = []
        cli_matches = 0
        for i in indices:
            t0 = time.perf_counter()
            raw = _decode_ffmpeg_cli(clip, i, info.display_w, info.display_h)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cli_times.append(dt_ms)
            if hashlib.md5(raw).hexdigest() == refs[i]:
                cli_matches += 1

        pyav_med = statistics.median(pyav_times)
        pyav_p95 = sorted(pyav_times)[int(0.95 * (len(pyav_times) - 1))]
        cli_med = statistics.median(cli_times)
        cli_p95 = sorted(cli_times)[int(0.95 * (len(cli_times) - 1))]
        logger.info(
            "%s (%dx%d, n=%d): PyAV %d/%d exact, med=%.1fms p95=%.1fms | FFmpegCLI %d/%d exact, med=%.1fms p95=%.1fms",
            label,
            info.display_w,
            info.display_h,
            sample_count,
            pyav_matches,
            sample_count,
            pyav_med,
            pyav_p95,
            cli_matches,
            sample_count,
            cli_med,
            cli_p95,
        )


if __name__ == "__main__":
    main()
