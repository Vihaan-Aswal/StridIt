"""End-to-end pipeline spike: decode -> EdgeTAM track -> union crop -> MatAnyone 2 -> refine.

Implements PB-03 (E-M04, D-05, D-06, D-07, D-08, D-15, NFR-P4).
Runs EdgeTAM and MatAnyone 2 in separate child processes (D-07) to release VRAM cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

logger = logging.getLogger("spike_e2e")

EDGETAM_CFG = "configs/edgetam.yaml"
EDGETAM_CKPT = Path(r"D:\Video Masking Project Downloads\weights\edgetam.pt")
TARGET_CROP_PIXELS = 416_768  # ~0.42 MP (D-05)


def _decode_proxy_jpegs(
    video_path: Path, out_dir: Path, max_frames: int, proxy_h: int = 720
) -> tuple[int, int, int, int, int, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, proxy_h / float(src_h)) if src_h > 0 else 1.0
    pw = max(2, (int(round(src_w * scale)) // 2) * 2)
    ph = max(2, (int(round(src_h * scale)) // 2) * 2)

    count = 0
    try:
        while count < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            proxy = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
            cv2.imwrite(str(out_dir / f"{count:05d}.jpg"), proxy, [cv2.IMWRITE_JPEG_QUALITY, 92])
            count += 1
    finally:
        cap.release()
    return count, src_w, src_h, pw, ph, time.perf_counter() - t0


def _worker_track(frames_dir: Path, masks_dir: Path, px: float, py: float, stats_json: Path) -> int:
    from sam2.build_sam import build_sam2_video_predictor

    masks_dir.mkdir(parents=True, exist_ok=True)
    predictor = build_sam2_video_predictor(EDGETAM_CFG, ckpt_path=str(EDGETAM_CKPT), device="cuda")
    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
        t_c0 = time.perf_counter()
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            points=np.array([[px, py]], dtype=np.float32),
            labels=np.array([1], dtype=np.int32),
        )
        torch.cuda.synchronize()
        click_s = time.perf_counter() - t_c0

        t_p0 = time.perf_counter()
        x0_u, y0_u, x1_u, y1_u = 10**9, 10**9, 0, 0
        count = 0
        for fidx, _obj_ids, logits in predictor.propagate_in_video(state):
            m = (logits[0, 0] > 0.0).detach().cpu().numpy().astype(np.uint8) * 255
            cv2.imwrite(str(masks_dir / f"{fidx:05d}.png"), m)
            ys, xs = np.where(m > 0)
            if len(xs) > 0:
                x0_u = min(x0_u, int(xs.min()))
                y0_u = min(y0_u, int(ys.min()))
                x1_u = max(x1_u, int(xs.max()))
                y1_u = max(y1_u, int(ys.max()))
            count += 1
        torch.cuda.synchronize()
        track_s = time.perf_counter() - t_p0

    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    stats_json.write_text(
        json.dumps(
            {
                "frames": count,
                "click_s": click_s,
                "track_s": track_s,
                "peak_mb": peak_mb,
                "bbox": [x0_u, y0_u, x1_u, y1_u],
            }
        ),
        encoding="utf-8",
    )
    return 0


def _worker_matte(
    video_path: Path,
    masks_dir: Path,
    max_frames: int,
    bbox_json: str,
    stats_json: Path,
) -> int:
    from matanyone2 import InferenceCore, MatAnyone2

    x0_p, y0_p, x1_p, y1_p = json.loads(bbox_json)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    first_mask = cv2.imread(str(masks_dir / "00000.png"), cv2.IMREAD_GRAYSCALE)
    if first_mask is None:
        raise RuntimeError("Missing frame-0 mask")
    mh, mw = first_mask.shape[:2]

    if x1_p <= x0_p or y1_p <= y0_p:
        cx0, cy0, cx1, cy1 = 0, 0, src_w, src_h
    else:
        sx, sy = src_w / float(mw), src_h / float(mh)
        pad = 32
        cx0 = max(0, int(x0_p * sx) - pad)
        cy0 = max(0, int(y0_p * sy) - pad)
        cx1 = min(src_w, int(x1_p * sx) + pad)
        cy1 = min(src_h, int(y1_p * sy) + pad)

    crop_src_w, crop_src_h = max(64, cx1 - cx0), max(64, cy1 - cy0)
    scale = min(1.0, math.sqrt(TARGET_CROP_PIXELS / float(crop_src_w * crop_src_h)))
    in_w = max(64, (int(round(crop_src_w * scale)) // 2) * 2)
    in_h = max(64, (int(round(crop_src_h * scale)) // 2) * 2)

    crops: list[np.ndarray] = []
    try:
        while len(crops) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            crop = cv2.cvtColor(bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB)
            crops.append(cv2.resize(crop, (in_w, in_h), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()

    frames_t = torch.from_numpy(
        np.stack(crops, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    ).to("cuda")
    mask_full = cv2.resize(first_mask, (src_w, src_h), interpolation=cv2.INTER_NEAREST)
    mask_crop = cv2.resize(mask_full[cy0:cy1, cx0:cx1], (in_w, in_h), interpolation=cv2.INTER_NEAREST)
    mask_t = torch.from_numpy(mask_crop.astype(np.float32)).to("cuda")

    model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2").to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    proc = InferenceCore(model, cfg=model.cfg)

    t_m0 = time.perf_counter()
    alphas: list[np.ndarray] = []
    with torch.inference_mode():
        for i in range(len(crops)):
            out = proc.step(frames_t[i], mask_t, objects=[1]) if i == 0 else proc.step(frames_t[i])
            alpha = proc.output_prob_to_mask(out).detach().cpu().numpy().astype(np.float32)
            alphas.append(alpha)
    torch.cuda.synchronize()
    matte_s = time.perf_counter() - t_m0
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2

    # Fast edge-refine timing (separable blur proxy, D-08)
    t_r0 = time.perf_counter()
    for a in alphas:
        _ = cv2.GaussianBlur(a, (5, 5), 0.0)
    refine_s = time.perf_counter() - t_r0

    stats_json.write_text(
        json.dumps(
            {
                "frames": len(crops),
                "crop_src": [crop_src_w, crop_src_h],
                "matte_in": [in_w, in_h],
                "matte_s": matte_s,
                "refine_s": refine_s,
                "peak_mb": peak_mb,
            }
        ),
        encoding="utf-8",
    )
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--x", type=float, default=-1.0)
    parser.add_argument("--y", type=float, default=-1.0)
    parser.add_argument("--worker", choices=("track", "matte"))
    parser.add_argument("--frames-dir", type=Path)
    parser.add_argument("--masks-dir", type=Path)
    parser.add_argument("--stats-json", type=Path)
    parser.add_argument("--bbox-json", type=str, default="[0,0,0,0]")
    args = parser.parse_args()

    if args.worker == "track":
        assert args.frames_dir and args.masks_dir and args.stats_json
        return _worker_track(args.frames_dir, args.masks_dir, args.x, args.y, args.stats_json)
    if args.worker == "matte":
        assert args.masks_dir and args.stats_json
        return _worker_matte(args.video, args.masks_dir, args.frames, args.bbox_json, args.stats_json)

    tmp_root = Path(os.environ.get("TEMP", r"D:\Video Masking Project Downloads\tmp"))
    work_dir = tmp_root / f"pb03_e2e_{args.video.stem}"
    frames_dir = work_dir / "frames"
    masks_dir = work_dir / "masks"
    track_stats = work_dir / "track.json"
    matte_stats = work_dir / "matte.json"

    try:
        n, sw, sh, pw, ph, decode_s = _decode_proxy_jpegs(args.video, frames_dir, args.frames)
        px = (args.x * (pw / float(sw))) if args.x >= 0 else (pw * 0.5)
        py = (args.y * (ph / float(sh))) if args.y >= 0 else (ph * 0.5)

        r1 = subprocess.run(
            [
                sys.executable,
                __file__,
                str(args.video),
                "--worker",
                "track",
                "--frames-dir",
                str(frames_dir),
                "--masks-dir",
                str(masks_dir),
                "--stats-json",
                str(track_stats),
                "--x",
                str(px),
                "--y",
                str(py),
            ],
            check=False,
        )
        if r1.returncode != 0:
            return r1.returncode
        ts = json.loads(track_stats.read_text(encoding="utf-8"))

        r2 = subprocess.run(
            [
                sys.executable,
                __file__,
                str(args.video),
                "--worker",
                "matte",
                "--frames",
                str(n),
                "--masks-dir",
                str(masks_dir),
                "--stats-json",
                str(matte_stats),
                "--bbox-json",
                json.dumps(ts["bbox"]),
            ],
            check=False,
        )
        if r2.returncode != 0:
            return r2.returncode
        ms = json.loads(matte_stats.read_text(encoding="utf-8"))

        total_s = decode_s + ts["track_s"] + ms["matte_s"] + ms["refine_s"]
        logger.info(
            "spike_e2e | clip=%s (%dx%d -> %dx%d proxy, %df) | decode=%.2fs | "
            "click=%.3fs | track=%.2fs (%.1f ms/f, peak=%.1f MB) | "
            "crop=%dx%d -> %dx%d | matte=%.2fs (%.3f s/f, peak=%.1f MB) | "
            "refine=%.3fs | total=%.2fs (%.3f s/f, %.2f fps)",
            args.video.name,
            sw,
            sh,
            pw,
            ph,
            n,
            decode_s,
            ts["click_s"],
            ts["track_s"],
            (ts["track_s"] / n) * 1000.0,
            ts["peak_mb"],
            ms["crop_src"][0],
            ms["crop_src"][1],
            ms["matte_in"][0],
            ms["matte_in"][1],
            ms["matte_s"],
            ms["matte_s"] / n,
            ms["peak_mb"],
            ms["refine_s"],
            total_s,
            total_s / n,
            n / total_s,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
