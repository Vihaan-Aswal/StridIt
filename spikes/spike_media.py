"""Media pipeline baseline spike: decode, encode, and matte export speeds.

Implements PB-03 (E-M05, D-09, D-10, D-11).
Measures CPU vs CUDA/D3D11VA decode fps, libx264 vs h264_nvenc vs hevc_nvenc encode fps,
and matte preset export speeds (ProRes 4444+alpha, ProRes 422 HQ gray, FFV1 gray, PNG gray, x264 CRF12).
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

logger = logging.getLogger("spike_media")


def _run_timed(cmd: list[str]) -> tuple[bool, float]:
    t0 = time.perf_counter()
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return res.returncode == 0, time.perf_counter() - t0


def _frame_count(video_path: Path, max_frames: int) -> int:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        total = int(res.stdout.strip())
    except ValueError:
        total = max_frames
    return min(total, max_frames)


def run_benchmark(video_path: Path, max_frames: int) -> None:
    tmp_root = Path(os.environ.get("TEMP", r"D:\Video Masking Project Downloads\tmp"))
    work_dir = tmp_root / f"pb03_media_{video_path.stem}"
    work_dir.mkdir(parents=True, exist_ok=True)
    n = _frame_count(video_path, max_frames)

    try:
        # 1. Decode benchmarks
        dec_results: list[str] = []
        for label, extra in (
            ("CPU", []),
            ("CUDA", ["-hwaccel", "cuda"]),
            ("D3D11VA", ["-hwaccel", "d3d11va"]),
            ("DXVA2", ["-hwaccel", "dxva2"]),
        ):
            ok, dt = _run_timed(
                ["ffmpeg", "-y", "-v", "error", *extra, "-i", str(video_path), "-frames:v", str(n), "-f", "null", "-"]
            )
            fps = (n / dt) if (ok and dt > 0) else 0.0
            dec_results.append(f"{label}={fps:.1f}fps" if ok else f"{label}=ERR")

        # 2. Encode benchmarks
        enc_results: list[str] = []
        for label, args_enc, ext in (
            ("libx264_crf18", ["-c:v", "libx264", "-preset", "medium", "-crf", "18"], "mp4"),
            ("h264_nvenc_p5", ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"], "mp4"),
            ("hevc_nvenc", ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"], "mp4"),
        ):
            out = work_dir / f"{label}.{ext}"
            ok, dt = _run_timed(
                ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-frames:v", str(n), "-an", *args_enc, str(out)]
            )
            fps = (n / dt) if (ok and dt > 0) else 0.0
            mb = (out.stat().st_size / 1024**2) if out.exists() else 0.0
            enc_results.append(f"{label}={fps:.1f}fps/{mb:.1f}MB" if ok else f"{label}=ERR")

        # 3. Matte format benchmarks
        matte_results: list[str] = []
        for label, args_m, out_name in (
            ("prores4444_alpha", ["-vf", "format=yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4"], "m4444.mov"),
            ("prores422hq_gray", ["-vf", "format=yuv422p10le", "-c:v", "prores_ks", "-profile:v", "3"], "m422hq.mov"),
            ("ffv1_gray", ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "gray"], "mffv1.mkv"),
            ("x264_crf12", ["-vf", "format=yuv420p", "-c:v", "libx264", "-preset", "fast", "-crf", "12"], "mx264.mp4"),
        ):
            out = work_dir / out_name
            ok, dt = _run_timed(
                ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-frames:v", str(n), "-an", *args_m, str(out)]
            )
            ms_f = (dt / n) * 1000.0 if (ok and n > 0) else 0.0
            matte_results.append(f"{label}={ms_f:.1f}ms/f" if ok else f"{label}=ERR")

        png_dir = work_dir / "png_seq"
        png_dir.mkdir(exist_ok=True)
        ok_png, dt_png = _run_timed(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-frames:v",
                str(n),
                "-an",
                "-pix_fmt",
                "gray",
                str(png_dir / "%05d.png"),
            ]
        )
        matte_results.append(f"png_gray={(dt_png / n) * 1000.0:.1f}ms/f" if ok_png else "png_gray=ERR")

        logger.info(
            "spike_media | clip=%s (%df) | decode: %s | encode: %s | matte: %s",
            video_path.name,
            n,
            ", ".join(dec_results),
            ", ".join(enc_results),
            ", ".join(matte_results),
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=96)
    args = parser.parse_args()
    run_benchmark(args.video, args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
