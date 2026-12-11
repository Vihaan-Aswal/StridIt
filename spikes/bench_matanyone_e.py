"""Apples-to-apples benchmark: MatAnyone-E vs MatAnyone 2 in eager FP32 on GTX 1650 Ti (E-M44).

Uses real EdgeTAM frame-0..23 masks from catalog.json prompts and VMT's real
union CropBox (preserving each clip's true subject aspect ratio). Benchmarks:
- 0.42 MP & 0.94 MP: MatAnyone 2 vs MatAnyone-E
- 1.50 MP & 2.07 MP (up to native crop size): MatAnyone-E only (within <= 3.2 GB NVML)
Saves side-by-side PNGs, results.json, and summary.md strictly on D:\\.
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MATANYONE_E_SRC = Path(r"D:\Video Masking Project Downloads\src\MatAnyone-E")
if str(MATANYONE_E_SRC) not in sys.path:
    sys.path.insert(0, str(MATANYONE_E_SRC))

CATALOG_PATH = Path(r"D:\Video Masking Project Downloads\footage\catalog.json")
MATANYONE_E_CKPT = Path(r"D:\Video Masking Project Downloads\models\matanyone_e\matanyone_e.pth")
OUT_DIR = Path(r"D:\Video Masking Project Downloads\reports\matanyone_e_spike")
TARGET_CLIPS = ("C1", "C2", "C9", "C10")
FRAME_COUNT = 24
WARMUP = 2


def _query_nvml_mb() -> float:
    import pynvml  # type: ignore[import-untyped]

    pynvml.nvmlInit()
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetMemoryInfo(h).used) / (1024.0 * 1024.0)
    finally:
        pynvml.nvmlShutdown()


def _compute_crop_size_unbounded(crop_w: int, crop_h: int, budget_mp: float) -> tuple[int, int]:
    """Compute even dimensions <= crop_w x crop_h within budget_mp (no 1.0 MP cap)."""
    budget_px = float(budget_mp) * 1_000_000.0
    scale = min(1.0, math.sqrt(budget_px / float(max(1, crop_w * crop_h))))
    lim_w = crop_w if crop_w % 2 == 0 else crop_w - 1
    lim_h = crop_h if crop_h % 2 == 0 else crop_h - 1
    out_w = max(2, min(lim_w, (int(math.floor(crop_w * scale)) // 2) * 2))
    out_h = max(2, min(lim_h, (int(math.floor(crop_h * scale)) // 2) * 2))
    while out_w * out_h > int(budget_px) and (out_w > 2 or out_h > 2):
        if out_w >= out_h and out_w > 2:
            out_w -= 2
        elif out_h > 2:
            out_h -= 2
        else:
            break
    return out_w, out_h


def _decode_and_track_real_edgetam(
    clip_path: Path,
    prompt: dict[str, Any],
    edgetam_ckpt: Path,
    work_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], int, int, int, int]:
    """Decode 24 frames (full + 720p proxy) and run real EdgeTAM with catalog.json prompts."""
    import av
    import torch
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from sam2.build_sam import build_sam2_video_predictor  # type: ignore[import-untyped]

    from vmt.workers.tracker import _offline_timm_backbone

    full_frames: list[np.ndarray] = []
    with av.open(str(clip_path)) as container:
        stream = container.streams.video[0]
        for i, f in enumerate(container.decode(stream)):
            if i >= FRAME_COUNT:
                break
            full_frames.append(f.to_ndarray(format="rgb24"))

    full_h, full_w = full_frames[0].shape[:2]
    scale = min(1.0, 720.0 / float(full_h))
    pw = max(2, (int(round(full_w * scale)) // 2) * 2)
    ph = max(2, (int(round(full_h * scale)) // 2) * 2)

    proxy_dir = work_dir / "proxy_jpg"
    proxy_dir.mkdir(parents=True, exist_ok=True)
    for i, rgb in enumerate(full_frames):
        prgb = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        cv2.imwrite(
            str(proxy_dir / f"{i:05d}.jpg"),
            cv2.cvtColor(prgb, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )

    pts_raw = prompt["points"]
    lbl_raw = prompt["labels"]
    sx = pw / float(full_w)
    sy = ph / float(full_h)
    pts_arr = np.array([[float(p[0]) * sx, float(p[1]) * sy] for p in pts_raw], dtype=np.float32)
    lbl_arr = np.array([int(v) for v in lbl_raw], dtype=np.int32)

    GlobalHydra.instance().clear()
    initialize_config_module("sam2", version_base="1.2")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with _offline_timm_backbone():
        predictor = build_sam2_video_predictor(
            "configs/edgetam.yaml", ckpt_path=str(edgetam_ckpt), device="cuda"
        )

    masks: list[np.ndarray] = []
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=False):
        state = predictor.init_state(video_path=str(proxy_dir), offload_video_to_cpu=True)
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            points=pts_arr,
            labels=lbl_arr,
        )
        for _fidx, _obj_ids, logits in predictor.propagate_in_video(state):
            m = (logits[0, 0] > 0.0).detach().cpu().numpy().astype(np.uint8) * np.uint8(255)
            masks.append(m)

    del state, predictor
    gc.collect()
    torch.cuda.empty_cache()
    return full_frames, masks, full_w, full_h, pw, ph


def _run_matanyone2(
    crops: list[np.ndarray], seed: np.ndarray, budget_mp: float, ckpt_override: Path
) -> dict[str, Any]:
    import torch
    from matanyone2 import InferenceCore  # type: ignore[import-untyped]

    from vmt.workers.matting import MatAnyone2Matter

    matter = MatAnyone2Matter(budget_mp=budget_mp, ckpt_override=ckpt_override)
    t_load0 = time.perf_counter()
    matter.load()
    load_s = time.perf_counter() - t_load0

    torch.cuda.reset_peak_memory_stats()
    peak_nvml = _query_nvml_mb()
    alphas: list[np.ndarray] = []
    steady_ms: list[float] = []

    t_total0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=False):
        proc = InferenceCore(matter._model, cfg=matter._model.cfg, device="cuda")
        mask_t = torch.from_numpy(seed.astype(np.float32)).to("cuda")
        for idx, rgb in enumerate(crops):
            ft = torch.from_numpy(
                np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
            ).to("cuda")
            if idx == 0:
                proc.step(ft, mask_t, objects=[1])
                out = proc.step(ft, first_frame_pred=True)
                for _ in range(WARMUP):
                    out = proc.step(ft, first_frame_pred=True)
            else:
                torch.cuda.synchronize()
                t_f0 = time.perf_counter()
                out = proc.step(ft)
                torch.cuda.synchronize()
                steady_ms.append((time.perf_counter() - t_f0) * 1000.0)
            a = proc.output_prob_to_mask(out).detach().cpu().numpy().astype(np.float32)
            alphas.append(np.rint(a * 255.0).clip(0, 255).astype(np.uint8))
            peak_nvml = max(peak_nvml, _query_nvml_mb())
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t_total0
    peak_torch = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    med_ms = float(np.median(steady_ms)) if steady_ms else 0.0

    del proc
    matter.unload()
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "load_s": round(load_s, 3),
        "total_s": round(total_s, 3),
        "steady_spf": round(med_ms / 1000.0, 4),
        "steady_fps": round(1000.0 / max(1e-6, med_ms), 2),
        "peak_torch_mb": round(peak_torch, 1),
        "peak_nvml_mb": round(peak_nvml, 1),
        "alphas": alphas,
    }


def _run_matanyone_e(crops: list[np.ndarray], seed: np.ndarray) -> dict[str, Any]:
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from matanyone_e.inference.inference_core import InferenceCore  # type: ignore[import-untyped]
    from matanyone_e.model.matanyone_e import MatAnyoneE  # type: ignore[import-untyped]
    from omegaconf import open_dict

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    GlobalHydra.instance().clear()
    cfg_dir = str(MATANYONE_E_SRC / "matanyone_e" / "config")
    t_load0 = time.perf_counter()
    with initialize_config_dir(version_base="1.3.2", config_dir=cfg_dir, job_name="bench_me"):
        cfg = compose(config_name="eval_matanyone_config")
        with open_dict(cfg):
            cfg["weights"] = str(MATANYONE_E_CKPT)
            cfg.model.pretrained_resnet = False
    model = MatAnyoneE(cfg, single_object=True).to("cuda").float().eval()
    weights = torch.load(str(MATANYONE_E_CKPT), map_location="cuda")
    model.load_state_dict(weights, strict=True)
    load_s = time.perf_counter() - t_load0

    torch.cuda.reset_peak_memory_stats()
    peak_nvml = _query_nvml_mb()
    alphas: list[np.ndarray] = []
    steady_ms: list[float] = []

    t_total0 = time.perf_counter()
    try:
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", enabled=False):
            proc = InferenceCore(model, cfg=model.cfg)
            mask_t = torch.from_numpy(seed.astype(np.float32)).to("cuda")
            for idx, rgb in enumerate(crops):
                ft = torch.from_numpy(
                    np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
                ).to("cuda")
                if idx == 0:
                    proc.step(ft, mask_t, objects=[1])
                    out = proc.step(ft, first_frame_pred=True)
                    for _ in range(WARMUP):
                        out = proc.step(ft, first_frame_pred=True)
                else:
                    torch.cuda.synchronize()
                    t_f0 = time.perf_counter()
                    out = proc.step(ft)
                    torch.cuda.synchronize()
                    steady_ms.append((time.perf_counter() - t_f0) * 1000.0)
                a = proc.output_prob_to_mask(out).detach().cpu().numpy().astype(np.float32)
                alphas.append(np.rint(a * 255.0).clip(0, 255).astype(np.uint8))
                peak_nvml = max(peak_nvml, _query_nvml_mb())
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return {"oom": True}

    total_s = time.perf_counter() - t_total0
    peak_torch = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    med_ms = float(np.median(steady_ms)) if steady_ms else 0.0

    del proc, model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "oom": False,
        "load_s": round(load_s, 3),
        "total_s": round(total_s, 3),
        "steady_spf": round(med_ms / 1000.0, 4),
        "steady_fps": round(1000.0 / max(1e-6, med_ms), 2),
        "peak_torch_mb": round(peak_torch, 1),
        "peak_nvml_mb": round(peak_nvml, 1),
        "alphas": alphas,
    }


def _save_pair_png(
    out_path: Path, rgb: np.ndarray, seed: np.ndarray, a2: np.ndarray, ae: np.ndarray
) -> tuple[float, float]:
    b2, be = a2 > 127, ae > 127
    iou = int(np.count_nonzero(b2 & be)) / float(max(1, int(np.count_nonzero(b2 | be))))
    mad = float(np.mean(np.abs(a2.astype(np.float32) - ae.astype(np.float32))))
    diff = np.clip(np.abs(a2.astype(np.int16) - ae.astype(np.int16)) * 3, 0, 255).astype(np.uint8)
    panel = np.concatenate(
        [
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(seed, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(a2, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(ae, cv2.COLOR_GRAY2BGR),
            cv2.applyColorMap(diff, cv2.COLORMAP_INFERNO),
        ],
        axis=1,
    )
    cv2.imwrite(str(out_path), panel)
    return round(iou, 4), round(mad, 2)


def _save_highres_png(out_path: Path, rgb: np.ndarray, seed: np.ndarray, ae: np.ndarray) -> None:
    panel = np.concatenate(
        [
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(seed, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(ae, cv2.COLOR_GRAY2BGR),
        ],
        axis=1,
    )
    cv2.imwrite(str(out_path), panel)


def main() -> int:
    from vmt.core.models import verify_model_weights
    from vmt.pipeline.matting import mask_bbox_xyxy, prepare_first_mask_crop, scale_and_pad_box

    edgetam_ckpt = verify_model_weights("edgetam")
    m2_ckpt = verify_model_weights("matanyone2")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=r"D:\Video Masking Project Downloads\tmp") as tmp_root:
        empty_cache = Path(tmp_root) / "empty_cache"
        empty_cache.mkdir()
        for k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TORCH_HOME", "TIMM_CACHE_DIR", "XDG_CACHE_HOME"):
            os.environ[k] = str(empty_cache)
        os.environ["HF_HUB_OFFLINE"] = "1"

        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        clips_by_id = {c["id"]: c for c in catalog["clips"]}
        results: list[dict[str, Any]] = []

        for cid in TARGET_CLIPS:
            entry = clips_by_id[cid]
            clip_work = Path(tmp_root) / cid
            full_frames, masks, full_w, full_h, pw, ph = _decode_and_track_real_edgetam(
                Path(entry["path"]), entry["prompt"], edgetam_ckpt, clip_work
            )

            # Real union CropBox across frames 0..23
            boxes = [b for m in masks if (b := mask_bbox_xyxy(m)) is not None]
            ux0 = min(b[0] for b in boxes)
            uy0 = min(b[1] for b in boxes)
            ux1 = max(b[2] for b in boxes)
            uy1 = max(b[3] for b in boxes)
            crop_box = scale_and_pad_box((ux0, uy0, ux1, uy1), pw, ph, full_w, full_h)

            for budget_mp in (0.42, 0.94, 1.50, 2.07):
                mw, mh = _compute_crop_size_unbounded(crop_box.width, crop_box.height, budget_mp)
                crops = [
                    cv2.resize(
                        f[crop_box.y0 : crop_box.y1, crop_box.x0 : crop_box.x1],
                        (mw, mh),
                        interpolation=cv2.INTER_AREA,
                    )
                    for f in full_frames
                ]
                seed = prepare_first_mask_crop(masks[0], crop_box, mw, mh, full_w, full_h)
                mid = len(crops) // 2

                if budget_mp <= 0.94:
                    r2 = _run_matanyone2(crops, seed, budget_mp, m2_ckpt)
                    re_ = _run_matanyone_e(crops, seed)
                    iou, mad = _save_pair_png(
                        OUT_DIR / f"{cid}_{budget_mp:.2f}mp_f{mid:02d}.png",
                        crops[mid],
                        seed,
                        r2["alphas"][mid],
                        re_["alphas"][mid],
                    )
                    row = {
                        "clip": cid,
                        "budget_mp": budget_mp,
                        "native_crop": f"{crop_box.width}x{crop_box.height}",
                        "size": f"{mw}x{mh}",
                        "m2_steady_fps": r2["steady_fps"],
                        "m2_total_s": r2["total_s"],
                        "m2_torch_mb": r2["peak_torch_mb"],
                        "m2_nvml_mb": r2["peak_nvml_mb"],
                        "me_steady_fps": re_["steady_fps"],
                        "me_total_s": re_["total_s"],
                        "me_torch_mb": re_["peak_torch_mb"],
                        "me_nvml_mb": re_["peak_nvml_mb"],
                        "steady_speedup": round(re_["steady_fps"] / max(1e-6, r2["steady_fps"]), 2),
                        "mid_iou": iou,
                        "mid_mad": mad,
                    }
                else:
                    re_ = _run_matanyone_e(crops, seed)
                    if not re_.get("oom"):
                        _save_highres_png(
                            OUT_DIR / f"{cid}_{budget_mp:.2f}mp_me_only_f{mid:02d}.png",
                            crops[mid],
                            seed,
                            re_["alphas"][mid],
                        )
                    row = {
                        "clip": cid,
                        "budget_mp": budget_mp,
                        "native_crop": f"{crop_box.width}x{crop_box.height}",
                        "size": f"{mw}x{mh}",
                        "me_only": True,
                        "oom": bool(re_.get("oom", False)),
                        "me_steady_fps": re_.get("steady_fps"),
                        "me_total_s": re_.get("total_s"),
                        "me_torch_mb": re_.get("peak_torch_mb"),
                        "me_nvml_mb": re_.get("peak_nvml_mb"),
                    }
                results.append(row)
                print(json.dumps(row), flush=True)

        (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
