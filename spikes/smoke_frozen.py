"""Frozen-app GPU smoke test: EdgeTAM (5 frames) + MatAnyone 2 (5 frames) in --onedir mode.

Implements PB-07 (T-I07, P-16, R-24, D-07, D-13).
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

logger = logging.getLogger("smoke_frozen")

EDGETAM_CFG = "configs/edgetam.yaml"
EDGETAM_CKPT = Path(r"D:\Video Masking Project Downloads\weights\edgetam.pt")
DEFAULT_FRAMES_DIR = Path(r"D:\Video Masking Project Downloads\tmp\pb07\frames")


def _generate_frames(out_dir: Path, count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = np.full((720, 1280, 3), (40, 80, 120), dtype=np.uint8)
    for idx in range(count):
        frame = base.copy()
        cv2.circle(frame, (300 + idx * 20, 360), 90, (230, 210, 180), -1)
        cv2.imwrite(str(out_dir / f"{idx:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])


def _run_track(frames_dir: Path) -> int:
    from sam2.build_sam import build_sam2_video_predictor

    t0 = time.perf_counter()
    predictor = build_sam2_video_predictor(EDGETAM_CFG, ckpt_path=str(EDGETAM_CKPT), device="cuda")
    with torch.inference_mode():
        state = predictor.init_state(video_path=str(frames_dir))
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            points=np.array([[300.0, 360.0]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32),
        )
        tracked = sum(1 for _ in predictor.propagate_in_video(state))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    logger.info("track_ok: frames=%d elapsed=%.2fs peak_vram_mb=%.1f", tracked, elapsed, torch.cuda.max_memory_allocated() / 1024**2)
    return 0 if tracked == 5 else 1


def _run_matte() -> int:
    from matanyone2 import InferenceCore, MatAnyone2

    t0 = time.perf_counter()
    model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2").to("cuda").eval()
    processor = InferenceCore(model, cfg=model.cfg)
    h, w = 512, 814
    frames = torch.rand((5, 3, h, w), dtype=torch.float32, device="cuda")
    mask = torch.zeros((h, w), dtype=torch.float32, device="cuda")
    mask[100:400, 200:600] = 255.0

    with torch.inference_mode():
        for idx in range(5):
            out = processor.step(frames[idx], mask, objects=[1]) if idx == 0 else processor.step(frames[idx])
            alpha = processor.output_prob_to_mask(out)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    logger.info("matte_ok: shape=%s elapsed=%.2fs peak_vram_mb=%.1f", tuple(alpha.shape), elapsed, torch.cuda.max_memory_allocated() / 1024**2)
    return 0 if tuple(alpha.shape) == (h, w) else 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("track", "matte"))
    parser.add_argument("--frames-dir", default=str(DEFAULT_FRAMES_DIR))
    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    if args.role == "track":
        return _run_track(frames_dir)
    if args.role == "matte":
        return _run_matte()

    t_start = time.perf_counter()
    try:
        _generate_frames(frames_dir, 5)
        for role in ("track", "matte"):
            cmd = [sys.executable, "--role", role, "--frames-dir", str(frames_dir)]
            res = subprocess.run(cmd, check=False)
            if res.returncode != 0:
                logger.error("worker %s failed with %d", role, res.returncode)
                return res.returncode
    finally:
        shutil.rmtree(frames_dir, ignore_errors=True)

    logger.info("smoke_frozen_ok: total_elapsed=%.2fs python_on_path=%s", time.perf_counter() - t_start, os.environ.get("PATH", ""))
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
