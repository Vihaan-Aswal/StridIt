"""Standalone EdgeTAM memory growth benchmark on 100, 200, and 300 synthetic 720p frames.

Implements PB-09 (P-10, R-19, T-R04).
Measures process peak RAM (MB and MB/frame), torch.cuda.max_memory_allocated(),
torch.cuda.max_memory_reserved(), and NVML GPU VRAM on FP32 native-1024 EdgeTAM.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import pynvml
import torch
from sam2.build_sam import build_sam2_video_predictor

logger = logging.getLogger("bench_edgetam_memory")

FRAME_W = 1280
FRAME_H = 720
EDGETAM_CFG = "configs/edgetam.yaml"
EDGETAM_CKPT = Path(r"D:\Video Masking Project Downloads\weights\edgetam.pt")


def _generate_synthetic_jpegs(out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    img[:, :, 0] = 40
    img[:, :, 1] = 80
    img[:, :, 2] = 120
    for idx in range(count):
        frame = img.copy()
        cx = 200 + (idx * 3) % (FRAME_W - 400)
        cv2.circle(frame, (cx, FRAME_H // 2), 90, (230, 210, 180), -1)
        cv2.imwrite(str(out_dir / f"{idx:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _run_single(count: int, offload_video: bool, offload_state: bool) -> None:
    tmp_root = Path(os.environ.get("TEMP", r"D:\Video Masking Project Downloads\tmp"))
    frames_dir = tmp_root / f"pb09_frames_{count}"
    proc = psutil.Process(os.getpid())

    pynvml.nvmlInit()
    nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)

    try:
        _generate_synthetic_jpegs(frames_dir, count)
        ram_before_mb = proc.memory_info().rss / (1024**2)

        predictor = build_sam2_video_predictor(
            EDGETAM_CFG,
            ckpt_path=str(EDGETAM_CKPT),
            device="cuda",
        )
        torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        frame_times_s: list[float] = []
        with torch.inference_mode():
            state = predictor.init_state(
                video_path=str(frames_dir),
                offload_video_to_cpu=offload_video,
                offload_state_to_cpu=offload_state,
            )
            ram_after_init_mb = proc.memory_info().rss / (1024**2)

            predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=1,
                points=np.array([[200.0, FRAME_H / 2.0]], dtype=np.float32),
                labels=np.array([1], dtype=np.int32),
            )

            tracked = 0
            t_prev = time.perf_counter()
            for _frame_idx, _obj_ids, _video_res_masks in predictor.propagate_in_video(state):
                torch.cuda.synchronize()
                t_now = time.perf_counter()
                frame_times_s.append(t_now - t_prev)
                t_prev = t_now
                tracked += 1

        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        med_frame_s = statistics.median(frame_times_s) if frame_times_s else 0.0
        med_fps = (1.0 / med_frame_s) if med_frame_s > 0 else 0.0

        mem_info = proc.memory_info()
        peak_ram_mb = getattr(mem_info, "peak_wset", mem_info.rss) / (1024**2)
        delta_init_mb = ram_after_init_mb - ram_before_mb
        delta_peak_mb = peak_ram_mb - ram_before_mb

        alloc_mb = torch.cuda.max_memory_allocated() / (1024**2)
        resv_mb = torch.cuda.max_memory_reserved() / (1024**2)
        nvml_mem = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle)
        nvml_used_mb = nvml_mem.used / (1024**2)

        logger.info(
            "frames=%d | offload_video=%s | offload_state=%s | tracked=%d | elapsed=%.2fs | "
            "med_fps=%.2f (%.1f ms/f) | ram_after_init=%.1f MB (delta=%.1f MB, %.2f MB/f) | "
            "peak_ram=%.1f MB (delta=%.1f MB, %.2f MB/f) | "
            "cuda_alloc=%.1f MB | cuda_resv=%.1f MB | nvml_used=%.1f MB",
            count,
            offload_video,
            offload_state,
            tracked,
            elapsed_s,
            med_fps,
            med_frame_s * 1000.0,
            ram_after_init_mb,
            delta_init_mb,
            delta_init_mb / count,
            peak_ram_mb,
            delta_peak_mb,
            delta_peak_mb / count,
            alloc_mb,
            resv_mb,
            nvml_used_mb,
        )
    finally:
        pynvml.nvmlShutdown()
        shutil.rmtree(frames_dir, ignore_errors=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, default=0, help="Run a single frame count in-process")
    parser.add_argument("--offload-video", action="store_true", help="Enable offload_video_to_cpu=True")
    parser.add_argument("--offload-state", action="store_true", help="Enable offload_state_to_cpu=True")
    args = parser.parse_args()

    if args.frames > 0:
        _run_single(args.frames, args.offload_video, args.offload_state)
        return 0

    for count in (100, 200, 300):
        cmd = [sys.executable, __file__, "--frames", str(count)]
        if args.offload_video:
            cmd.append("--offload-video")
        if args.offload_state:
            cmd.append("--offload-state")
        res = subprocess.run(cmd, check=False)
        if res.returncode != 0:
            return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
