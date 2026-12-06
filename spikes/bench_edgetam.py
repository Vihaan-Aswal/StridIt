"""EdgeTAM baseline benchmark (PB-03, E-M01, E-M15, D-03, D-04).

Measures FP32 native-1024 EdgeTAM with offload_video_to_cpu=True on a video clip:
init time, first-click time, median/p95 ms/frame and fps, and CUDA/NVML VRAM.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import pynvml
import torch
from sam2.build_sam import build_sam2_video_predictor

logger = logging.getLogger("bench_edgetam")

EDGETAM_CFG = "configs/edgetam.yaml"
EDGETAM_CKPT = Path(r"D:\Video Masking Project Downloads\weights\edgetam.pt")


def _extract_jpegs(video_path: Path, out_dir: Path, max_frames: int) -> tuple[int, int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    count = 0
    w, h = 0, 0
    try:
        while count < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if count == 0:
                h, w = frame.shape[:2]
            cv2.imwrite(str(out_dir / f"{count:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            count += 1
    finally:
        cap.release()
    return count, w, h


def run_benchmark(video_path: Path, max_frames: int, point_xy: tuple[float, float] | None) -> None:
    tmp_root = Path(os.environ.get("TEMP", r"D:\Video Masking Project Downloads\tmp"))
    frames_dir = tmp_root / f"pb03_edgetam_{video_path.stem}"
    pynvml.nvmlInit()
    nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    try:
        n_frames, w, h = _extract_jpegs(video_path, frames_dir, max_frames)
        px, py = point_xy if point_xy is not None else (w * 0.5, h * 0.5)

        t_init0 = time.perf_counter()
        predictor = build_sam2_video_predictor(EDGETAM_CFG, ckpt_path=str(EDGETAM_CKPT), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
        torch.cuda.synchronize()
        init_s = time.perf_counter() - t_init0

        t_click0 = time.perf_counter()
        with torch.inference_mode():
            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                points=np.array([[px, py]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )
        torch.cuda.synchronize()
        click_s = time.perf_counter() - t_click0

        frame_ms: list[float] = []
        with torch.inference_mode():
            t_prev = time.perf_counter()
            for _idx, _obj_ids, _masks in predictor.propagate_in_video(state):
                torch.cuda.synchronize()
                t_now = time.perf_counter()
                frame_ms.append((t_now - t_prev) * 1000.0)
                t_prev = t_now

        frame_ms.sort()
        med_ms = statistics.median(frame_ms)
        p95_ms = frame_ms[min(len(frame_ms) - 1, int(round(0.95 * (len(frame_ms) - 1))))]
        med_fps = 1000.0 / med_ms if med_ms > 0 else 0.0
        alloc_mb = torch.cuda.max_memory_allocated() / 1024**2
        resv_mb = torch.cuda.max_memory_reserved() / 1024**2
        nvml_mb = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle).used / 1024**2

        logger.info(
            "bench_edgetam | clip=%s (%dx%d, %df) | init=%.2fs | click=%.3fs | "
            "med=%.1f ms/f (%.2f fps) | p95=%.1f ms/f | alloc=%.1f MB | resv=%.1f MB | nvml=%.1f MB",
            video_path.name,
            w,
            h,
            n_frames,
            init_s,
            click_s,
            med_ms,
            med_fps,
            p95_ms,
            alloc_mb,
            resv_mb,
            nvml_mb,
        )
    finally:
        pynvml.nvmlShutdown()
        shutil.rmtree(frames_dir, ignore_errors=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--x", type=float, default=-1.0)
    parser.add_argument("--y", type=float, default=-1.0)
    args = parser.parse_args()
    pt = (args.x, args.y) if args.x >= 0 and args.y >= 0 else None
    run_benchmark(args.video, args.frames, pt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
