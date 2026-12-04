# 06. AI Pipeline Specification

## 1. Pipeline

```
prompt ► TRACKER (EdgeTAM, proxy, FP32) ► binary masks (proxy res)
        └ Draft quality: masks go to export as the matte (upscaled)
        └ Final quality:
          PLANNER (crop window + chunks) ► MATTING (MatAnyone 2, crop, FP32) ► alpha (crop res)
          ► [optional edge filter] ► upscale to crop size ► paste into full-frame matte ► EXPORT
```

## 2. Measured budget (reference PC, 1080p clip, E-M04)

| Stage | Measured | Notes |
|---|---|---|
| Decode (CPU) | about 10 ms/frame at 1080p; 4K H.264 about 9 ms/frame (109 fps) | E-M04, E-M05 |
| Tracker | 172 ms/frame (5.8 fps), peak 496 MB VRAM, first click to mask 0.39 s | E-M04 |
| Matting (0.42 MP crop) | 0.35 s/frame including warm-up and file writing, peak 719 MB | E-M04 |
| Edge filter + upscale (1140x1088) | 75 ms/frame on CPU | E-M04 |
| **Sum, one after the other** | **0.59 s/frame (1.7 fps)** | 300 frames about 3 min |

The 4K Final cost is **not measured** (P-09, R-01). CPU stages overlap the GPU stage in the pipeline, so end-to-end time approaches the GPU time (about 0.52 s/frame).

## 3. Tracker

| Item | Specification | Evidence |
|---|---|---|
| Model | EdgeTAM (Apache-2.0 code and checkpoint). Config `configs/edgetam.yaml`, fallback name `edgetam.yaml` | E-R04; names used in spikes |
| Input size | Native internal size 1024; frames come from a 720p proxy | E-M01 |
| Precision | **FP32**, no autocast. FP16 via autocast ran at 3.0 fps vs 5.6 to 5.9 for FP32 and gave different masks (IoU 0.985 average, 0.886 worst frame) | E-M01; corroborated by E-R07 |
| Prompts | Positive and negative points, rectangle, or a mask (hand-off). Coordinates in proxy pixels | `04` |
| Output | One binary mask per frame at proxy resolution | |
| Warm session | Model stays loaded while the user prompts and corrects (about 0.5 GB VRAM). Unloaded before Final starts | D-07 |
| Segments | At most 300 frames per segment; hand-off with the last mask (RAM reason in `04` section 8, P-10). The 0.5 GB VRAM peak was measured on 24 to 60 frames only; growth over 300 frames is UNVERIFIED | R-19 |
| Smaller internal size (768) | **Not adopted.** 8.1 to 8.3 fps and 316 MB, but a plain `image_size` override fails; it needs `image_size`, `self_attention.feat_sizes`, `cross_attention.q_sizes` and `k_sizes` changed together. On a tiny subject (0.3% of the frame) it agreed with native at IoU about 0.93 to 0.96 for about 50 of 60 frames, then diverged on the last frames | E-M02 |
| Prompt latency | Warm: 0.02 to 0.4 s. Cold first run: 0.57 s | E-M01, E-M04 |

## 4. Crop planner

Input: tracker masks for a chunk. Output: crop window and matting input size.

1. `union box` = bounding box of all mask pixels over the chunk's frames, scaled from proxy to full-resolution coordinates.
2. Add margin: `margin = 0.12` of the box width and height each side; clamp to the frame.
3. Matting scale `s = min(1, sqrt(budget_px / (crop_w * crop_h)))` with `budget_px = 0.42e6` (default) or `0.94e6` (High detail). Matting input size = crop size x `s`, each side rounded to an even number.
4. Never upscale before matting (`s ≤ 1`).
5. If the mask is empty in all frames of the chunk: skip the chunk, write an all-black matte, and warn.
6. Report "crop waste" = union crop area divided by the mean per-frame crop area. Measured 1.37 on the test clip (E-M04); if a chunk's waste exceeds 2.0 the chunk is split in half (initial rule, tuned under P-05).

Chunk length is **PENDING P-05**: start with one chunk when waste is at most 1.5, otherwise chunks of 48 frames; settle with T-Q04 and T-Q02 in M5.

## 5. Matting

| Item | Specification | Evidence |
|---|---|---|
| Model | MatAnyone 2 (`PeiqingYang/MatAnyone2`, 35.3M parameters). Package `matanyone2`: `MatAnyone2.from_pretrained`, `InferenceCore(model, device="cuda:0")`, `process_video(input_path, mask_path, output_path, n_warmup, save_image)` | Used in E-M03, E-M04 |
| Licence | S-Lab 1.0, **non-commercial only** (D-01) | E-R04 |
| Input | Folder of crop frames (JPEG quality 95) and the tracker mask of the chunk's first frame as a PNG (0/255) | E-M04 |
| Output | Alpha PNG frames (8-bit) found under a path containing `pha` or `alpha`; if only a video is written, read it as a lossy fallback and warn | E-M04 |
| Call | `n_warmup=2`, `save_image=True`; if the installed version rejects an argument, fall back to fewer arguments (done in `spikes/spike_e2e.py`) | E-M04 |
| Precision | FP32 | D-04 |
| Speed and VRAM | 0.42 MP: about 0.31 to 0.35 s/frame, 0.7 GB. 0.94 MP: 1.0 s/frame, 1.7 GB allocated but the GPU was full. **Whole 1080p frame: 17.9 s/frame and 7 GB allocated (spilled past 4 GB VRAM)** | E-M03 |
| Rule | **Whole-frame matting is forbidden** (D-06). 0.94 MP only if the VRAM guard passes | E-M03, E-R08 |
| Quality (0.42 vs 0.94 MP) | Shapes agree (IoU 0.994 to 0.997); 0.42 MP edges are about 1.25x softer in the hair on a tight crop (owner's measurement) | E-M06 |
| Non-human subjects | MatAnyone 2 is a human matting model; quality on other subjects is **UNVERIFIED** (R-13). Draft quality remains available | E-R09 |
| Weights licence | Implied by the upstream licence, not stated on the model card; keep the notice and consider asking the authors (R-14) | E-R04 |

### Matting module interface (A8)
```python
class Matter(Protocol):
    name: str
    budget_mp: float                       # default pixel budget
    def vram_estimate_bytes(self, w: int, h: int) -> int: ...
    def load(self) -> None: ...
    def run_chunk(self, in_dir: str, first_mask_png: str, out_dir: str, count: int) -> None: ...
    def unload(self) -> None: ...
```
Only this class changes when the matting model changes.

## 6. Post-processing

| Step | Specification | Evidence |
|---|---|---|
| Upscale | Alpha resized to the crop's full-resolution size, bicubic, clipped to 0 to 1 | E-M04 |
| Edge filter (optional, **default off**) | Fast guided filter against the grayscale full-resolution frame, radius `clip(round(2 x upscale), 4, 24)`, eps 2e-4, subsampling 2. 75 ms/frame at 1140x1088. Effect on the 1080p test: edge width 21.6 to 21.2 px, mean gradient 11.0 to 11.7, only 6.2% of pixels changed by more than 5/255; the outline did not change | E-M04, E-M07 |
| Paste | Place the alpha at the crop position in a full-size black matte | |
| Verdict | Not worth default CPU time at 1080p. 4K behaviour is **UNVERIFIED** (R-01) | D-08 |

## 7. Quality levels

| | Draft | Final |
|---|---|---|
| Stages | Tracker only; mask upscaled (bilinear) to full size | Tracker + matting (+ optional filter) |
| Speed | about 0.17 s/frame, interactive | about 0.52 to 0.59 s/frame, background job |
| Use | Checking, correcting, quick mattes | Delivery mattes with soft edges and hair |

## 8. VRAM guard (design; verified by T-R01, T-R02)

1. Check free VRAM before loading; refuse below the model need plus 500 MB.
2. Set the PyTorch per-process memory fraction to `vram_cap_gb / total VRAM` so exceeding the cap raises an out-of-memory error instead of silently using shared memory (the cap counts reserved memory, see `03` section 5).
3. Estimated need: tracker 0.5 GB, matting 0.7 GB at 0.42 MP, 1.7 GB at 0.94 MP (measured allocations, E-M01, E-M03). A fixed safety margin of 500 MB is added.
4. One GPU worker at a time (D-07).

Reason for the guard: whole-frame matting ran 58x slower than the 512 crop (17.9 vs 0.31 s/frame) because Windows spilled GPU memory into system RAM without an error (E-M03; mechanism described in E-R08).

## 9. Runtime and environment

| Item | Value |
|---|---|
| Python packages (measured configuration) | torch 2.14.1+cu126, CUDA 12.6, cuDNN 9.10.02, EdgeTAM repo (installed with `pip install -e`), `matanyone2` from `git+https://github.com/pq-yang/MatAnyone2.git`, OpenCV, NumPy (E-M09) |
| Process separation | Tracker and matting run in **separate processes**. Reason: independent VRAM release, and both packages use Hydra configuration; mixing them in one process is untested (the end-to-end spike always used separate processes, E-M04) |
| Pinning | Record exact versions and git commits at M0 (P-07). Do not upgrade PyTorch or the model packages without a CR |
| ONNX | Not used in v1: no working EdgeTAM memory-module export exists; exporting only MatAnyone 2 saves no install size (E-R01) |

## 10. Known limits (shown to the owner in release notes)

| Limit | Status |
|---|---|
| 4K matte softness | UNVERIFIED; 0.42 MP crop means about 3x upscale on a large 4K subject (R-01) |
| Occlusion and re-entry | Trackers can lose a subject after long occlusion or similar-looking objects; no recovery in v1 (E-R14, R-10) |
| Very small subjects | Tracker accuracy at reduced internal size drops; ROI crop is a v2 option (E-M02, E-R14) |
| Hair softness | About 1.25x softer at 0.42 MP than at 0.94 MP (E-M06) |
| Non-human subjects | UNVERIFIED (R-13) |
| Time | About 3 minutes for 10 s of 1080p at 30 fps in Final quality |

## 11. Deferred

SAM 3 text prompts, EfficientTAM quality tier, Kalman and re-identification recovery, bad-frame ranking, learned matting head, ONNX engine (all in `12` as deferred decisions with revisit triggers).
