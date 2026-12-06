"""MatAnyone 2 baseline benchmark (PB-03, E-M03, E-M11, D-04, D-05).

Measures FP32 0.42 MP crop matting on real video frames with 2 warm-up repeats
and reports total time, median/p95 s/frame, fps, and CUDA/NVML VRAM.
"""

from __future__ import annotations

import argparse
import logging
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import pynvml
import torch
from matanyone2 import InferenceCore, MatAnyone2

logger = logging.getLogger("bench_matanyone2")

TARGET_PIXELS = 416_768  # ~0.42 MP (512x814 in E-M03)


def _load_crop_frames(video_path: Path, max_frames: int) -> tuple[torch.Tensor, tuple[int, int]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    frames_np: list[np.ndarray] = []
    src_w, src_h = 0, 0
    try:
        while len(frames_np) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if len(frames_np) == 0:
                src_h, src_w = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames_np.append(rgb)
    finally:
        cap.release()

    scale = math.sqrt(TARGET_PIXELS / float(src_w * src_h))
    crop_w = max(64, (int(round(src_w * scale)) // 2) * 2)
    crop_h = max(64, (int(round(src_h * scale)) // 2) * 2)

    resized = [cv2.resize(f, (crop_w, crop_h), interpolation=cv2.INTER_AREA) for f in frames_np]
    arr = np.stack(resized, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).to("cuda", non_blocking=False)
    return tensor, (crop_w, crop_h)


def run_benchmark(video_path: Path, max_frames: int) -> None:
    pynvml.nvmlInit()
    nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    try:
        frames, (cw, ch) = _load_crop_frames(video_path, max_frames)
        n = frames.shape[0]
        mask = torch.zeros((ch, cw), dtype=torch.float32, device="cuda")
        mask[ch // 6 : (5 * ch) // 6, cw // 4 : (3 * cw) // 4] = 255.0

        model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2").to("cuda").eval()

        # 2 warm-up repeats (E-M03)
        for _ in range(2):
            proc_w = InferenceCore(model, cfg=model.cfg)
            with torch.inference_mode():
                for i in range(min(4, n)):
                    out = proc_w.step(frames[i], mask, objects=[1]) if i == 0 else proc_w.step(frames[i])
                    _ = proc_w.output_prob_to_mask(out)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        proc = InferenceCore(model, cfg=model.cfg)
        frame_s: list[float] = []
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(n):
                tf0 = time.perf_counter()
                out = proc.step(frames[i], mask, objects=[1]) if i == 0 else proc.step(frames[i])
                _ = proc.output_prob_to_mask(out)
                torch.cuda.synchronize()
                frame_s.append(time.perf_counter() - tf0)
        total_s = time.perf_counter() - t0

        frame_s.sort()
        med_s = statistics.median(frame_s)
        p95_s = frame_s[min(len(frame_s) - 1, int(round(0.95 * (len(frame_s) - 1))))]
        alloc_mb = torch.cuda.max_memory_allocated() / 1024**2
        resv_mb = torch.cuda.max_memory_reserved() / 1024**2
        nvml_mb = pynvml.nvmlDeviceGetMemoryInfo(nvml_handle).used / 1024**2

        logger.info(
            "bench_matanyone2 | clip=%s | crop=%dx%d (%.2f MP, %df) | total=%.2fs | "
            "avg=%.3f s/f (%.2f fps) | med=%.3f s/f | p95=%.3f s/f | "
            "alloc=%.1f MB | resv=%.1f MB | nvml=%.1f MB",
            video_path.name,
            cw,
            ch,
            (cw * ch) / 1e6,
            n,
            total_s,
            total_s / n,
            n / total_s,
            med_s,
            p95_s,
            alloc_mb,
            resv_mb,
            nvml_mb,
        )
    finally:
        pynvml.nvmlShutdown()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    run_benchmark(args.video, args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
