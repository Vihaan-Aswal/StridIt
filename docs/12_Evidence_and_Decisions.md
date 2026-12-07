# 12. Evidence and Decisions

## 1. Evidence classes and rules

| Class | Prefix | Definition | May justify |
|---|---|---|---|
| MEASURED | `E-M` | Run with a script in `spikes/` (or a test) on the reference PC, with arguments, date and raw numbers recorded | Any decision |
| RESEARCHED | `E-R` | Read from a primary source (paper, repository, licence text, vendor documentation); URL recorded | Facts and licences; performance only as a hint |
| JUDGMENT | `E-J` | Engineering reasoning with assumptions stated | UI wording and layout; otherwise only until a measurement is cheap |

Rules: (1) a number without a source is not evidence; (2) author-reported benchmarks on other GPUs are hints, never targets for the reference PC; (3) "UNVERIFIED" is a valid and honest status; (4) when a measurement contradicts research, the measurement wins and the research entry is annotated.

## 2. Decisions (summary)

| ID | Decision | Status | Evidence |
|---|---|---|---|
| D-01 | v1 is a personal, non-commercial tool | Accepted | E-R04 |
| D-02 | Runtime is PyTorch (CUDA 12.6); ONNX deferred | Accepted | E-R01, E-M09 |
| D-03 | Tracker is EdgeTAM at its native 1024 internal size, fed from a 720p proxy | Accepted | E-M01, E-M02, E-R10 |
| D-04 | FP32 precision everywhere; FP16 and INT8 not used | Accepted | E-M01, E-R07 |
| D-05 | Matting is MatAnyone 2 on a crop, 0.42 MP default, 0.94 MP optional | Accepted | E-M03, E-M04, E-M06 |
| D-06 | Whole-frame matting is forbidden | Accepted | E-M03, E-R08 |
| D-07 | One GPU model at a time, each in its own worker process | Accepted | E-M01, E-M03, E-R08, E-J02 |
| D-08 | Edge filter is optional and off by default | Accepted | E-M07 |
| D-09 | CPU decode by default | Accepted | E-M05 |
| D-10 | Video with matte: h264_nvenc default, libx264 as maximum quality | Accepted | E-M05 |
| D-11 | Default matte preset ProRes 422 HQ grayscale; PNG sequence, ProRes 4444, FFV1, x264 as options | Accepted, range check pending (P-04) | E-M05, E-R11 |
| D-12 | UI is PySide6 (Qt), all Python | Accepted | E-R01, E-R05, E-J01 |
| D-13 | Packaging: PyInstaller one-folder plus installer; models downloaded on first run | Accepted | E-R02, E-R15 |
| D-14 | Control over stdin/stdout pipes with JSON; frames over shared memory | Accepted | E-J02, E-R02 |
| D-15 | Source is read-only; matte-only is the primary export; all writes atomic | Accepted | Owner requirement, E-R13 |
| D-16 | Two quality levels: Draft (tracker only) and Final (tracker + matting) | Accepted | E-M04 |
| D-17 | Masks stored at proxy resolution in chunks; ephemeral sessions; orphan sweep | Accepted | E-R13 |
| D-18 | Tracker internal size 768 not adopted | Accepted | E-M02 |
| D-19 | Matte uses displayed size (after rotation) and keeps every source frame | Accepted | E-M05, E-M08 |
| D-20 | Tracker works in segments of at most 300 frames with mask hand-off (size pending P-10) | Accepted (initial value) | E-J04 |

## 3. Evidence log

### 3.1 Measured

Common conditions: reference PC (`02` section 5); scripts are in `spikes/`. "Reported" means the owner ran an analysis and pasted the numbers.

| ID | Script / who | Date | Conditions | Result |
|---|---|---|---|---|
| **E-M01** | `bench_edgetam.py` | 2026-11-27 | 768x576, 10 fps clip, 60 frames, native 1024 internal size | **FP32:** init 7.56 s, first click 0.57 s (cold; later runs 0.31 to 0.63 s), median 169 to 171 ms/frame = 5.6 to 5.9 fps, PyTorch peak 505 MB, reserved 580 MB, GPU total in use 1405 MB. **FP16 autocast:** median 335 ms = 3.0 fps, peak 431 MB, no NaN, overlap with FP32 IoU 0.985 average, 0.886 minimum |
| **E-M02** | `bench_edgetam.py` (internal size options) | 2026-11-27/28 | Same clip; tiny subject (mask about 0.3% of the frame) | Setting only `image_size=768` fails: `AssertionError` in `apply_rotary_enc_v2` (`freqs_cis` shape), because `q_sizes`, `self_attention.feat_sizes`, `k_sizes` are hard-coded for 1024. With `image_size=768`, `feat_sizes=[24,24]`, `q_sizes=[48,48]`, `k_sizes=[16,16]` or `[12,12]`: 119 to 123 ms/frame = 8.1 to 8.3 fps, peak 316 MB, reserved 392 MB; both `k` variants gave identical numbers. Overlap with native: average 0.826, minimum 0.000, 6 frames below 0.5 (worst #58 = 0.00, #59 = 0.00, #57 = 0.01); every 6th frame: 0.94 0.96 0.93 0.93 0.94 0.94 0.88 0.94 0.93 0.11 |
| **E-M03** | `bench_matanyone2.py` | 2026-11-28 | 1920x1088 clip with a person, 24 frames, rough mask 11.4% of the frame, 2 warm-up repeats | **Crop 512x814 (0.42 MP):** 7.5 s, 0.31 s/frame (3.18 fps), peak 703 MB, reserved 930 MB, GPU total 1753 MB. **Crop 768x1220:** 23.9 s, 1.00 s/frame, peak 1693 MB, reserved 3556 MB, GPU total 4096 MB (full). **Whole frame 1906x1080:** 430.0 s, 17.92 s/frame (0.06 fps), peak 7038 MB, reserved 10250 MB, GPU full: spilled past 4 GB |
| **E-M04** | `spike_e2e.py` | 2026-11-28 | Same 1920x1088 clip, 24 frames, 1270x720 proxy, click at (761,198) | Tracker: first click 0.39 s, 172 ms/frame (5.8 fps), peak 496 MB. Decode of 24 frames 0.2 s (CPU). Union crop 1140x1088 source px, crop waste 1.37, matting input 664x634 (0.42 MP, 58% of source). Matting 8.3 s total = 0.35 s/frame, peak 719 MB, alpha read as PNG frames (call `save_image + n_warmup`). Refine (r=4, eps 2e-4) 75 ms/frame. **Sum 0.59 s/frame (1.68 fps)**: 300 frames about 3.0 min, 1800 frames about 18 min |
| **E-M05** | `spike_media.py` (two runs) | 2026-11-28 | 3840x2160 H.264 High yuv420p 8-bit, 24 fps CFR, first 4 s (96 frames); FFmpeg n8.1.3-41-ga8029b6528-20261127 | **Decode fps:** CPU 108.7 to 108.9; CUDA 84.2 to 84.6; QSV 73.8 to 75.1; D3D11VA 64.6 to 64.7; DXVA2 49.5 to 50.5. **Encode:** libx264 CRF18 6.0 to 6.7 fps, 5.6 MB, 56.9 dB; h264_nvenc p5 44.1 to 44.8 fps, 11.3 MB, 57.7 dB; h264_nvenc slow 25.8 to 26.6 fps, 10.0 MB, 58.6 dB; hevc_nvenc 51.4 to 54.0 fps, 9.4 MB, 56.3 dB. **Matte formats (ms/frame, MB/min):** ProRes 4444+alpha 304 to 331 / 2070; ProRes 422 HQ gray 194 / 649; FFV1 gray 24 to 26 / 29; PNG gray 29 to 30 / 52; x264 CRF12 94 to 102 / 63. All: 96 frames, 3840x2160, matching rate ("exact match"). Test matte is flat black/white (sizes are a lower bound for real mattes) |
| **E-M06** | Owner's analysis (reported) | 2026-11-28 | 24 frames, tight person crop; MatAnyone 2 at 512 vs 768 short side | Shape overlap IoU 0.9944, 0.9959, 0.9972, 0.9961, 0.9945 (frames 0, 6, 12, 18, 23). Hair edge width 512: 12.7, 10.2, 9.4, 10.6, 6.1 px; 768: 9.7, 8.4, 7.5, 8.6, 5.4 px, about 1.25x softer at 512. At 2x zoom over green, 512 hair tips look blobbier; skin and clothing the same. Previews matched raw PNG alpha (IoU 0.9993, 0.9995). Caveat: no ground-truth matte; subject filled 86% of the crop |
| **E-M07** | Owner's analysis (reported) | 2026-11-28 | Hair-detail window 256 px at 2x, 1080p, plain upscale vs guided filter | Edge width (10 to 90%) 21.6 to 21.2 px; mean gradient 11.0 to 11.7; mean pixel change 1.5/255; 6.2% of pixels changed by more than 5; outer silhouette unchanged |
| **E-M08** | Claude, sandbox (not the reference PC) | 2026-11-28 | FFmpeg 6.1.1, NumPy, OpenCV, synthetic clips | `spike_media.py` correctly reports VFR, rotation 90 and displayed size 720x1280 on a recipe clip (`r_frame_rate` 60/1, `avg_frame_rate` 11520/239); the recipe in `05` section 7 works; `spike_e2e.py --selftest` plumbing runs; guided filter on a synthetic edge lowered mean error 0.00664 to 0.00611; 35 ms at 2000x1300. Confirms script logic only |
| **E-M09** | `bench_*.py` headers | 2026-11-27/28 | | torch 2.14.1+cu126, CUDA 12.6, cuDNN 9.10.02, GTX 1650 Ti compute capability 7.5, 4096 MB VRAM, 805 MB in use at idle (research agent saw 248 to 318 MiB earlier), RAM 15.84 GB, free disk 16.9 to 18.3 GB *(historical pre-reset record; the reference PC was factory reset before `PB-02`/`PB-03`)* |
| **E-M10** | PB-02 / PB-12 environment & hardware check | 2026-12-04 | Post-reset reference PC; `.venv` + `dev_env.ps1` | Python 3.15.2, torch 2.14.1+cu126 (CUDA 12.6), FFmpeg 9.1-full_build-www.gyan.dev (NVENC/libx264/prores_ks/FFV1 verified), CPU Intel i5-10300H @ 2.50 GHz, RAM 15.84 GB, GTX 1650 Ti 4096 MB VRAM (3856.5 MB free), NVIDIA driver 610.91 (`>= 560.94`, P-15), NVML PID match confirmed on GTX 1650 Ti, `h264_nvenc` encode exit 0, free disk `C:\` 170.42 GB / 228.59 GB, `D:\` 542.07 GB / 703.12 GB |
| **E-M11** | MatAnyone2 5-frame CUDA runtime check | 2026-12-04 | Synthetic 5x 512x814 (0.42 MP) FP32 frames on CUDA (`MatAnyone2.from_pretrained('PeiqingYang/MatAnyone2')`) | Load 106.72 s (incl. initial HF/ResNet50 download to `D:\`), 5 frames 1.30 s (0.260 s/frame), `alpha` shape `(512, 814)`, `torch.cuda.max_memory_allocated()` 717.1 MB; `model.safetensors` SHA-256 `70D3BF1D85D0AAF2020F9EF3577239F4F83B77C2BA47FCA1EEBAAF872F9AD40F` |
| **E-M12** | `spikes/bench_qt_viewer.py` (PB-08) | 2026-12-04 | Synthetic 1280x720 RGB24 & RGBA32 frames, 3 warm-up discarded, 120 measured frames per case, subprocess-isolated | **RGB24 100%:** `QImage` med 3.26 ms / p95 4.28 ms vs `QOpenGL` med 6.87 ms / p95 7.39 ms. **RGB24 200%:** `QImage` med 8.39 ms / p95 10.51 ms vs `QOpenGL` med 6.88 ms / p95 7.12 ms. **RGBA32 100%:** `QImage` med 3.25 ms / p95 4.39 ms vs `QOpenGL` med 6.91 ms / p95 7.12 ms. **RGBA32 200%:** `QImage` med 7.05 ms / p95 7.96 ms vs `QOpenGL` med 6.90 ms / p95 7.27 ms. Both paths well under 33 ms (`NFR-P3`) |
| **E-M13** | `spikes/bench_edgetam_memory.py` (PB-09) | 2026-12-04 | EdgeTAM FP32 native-1024 on 100, 200, 300 synthetic 720p JPEG frames (subprocess-isolated) | **100f:** 20.33 s, peak RAM 2127.2 MB (delta 1586.9 MB, 15.87 MB/f), `cuda_alloc` 1695.6 MB, `cuda_resv` 1776.0 MB, `nvml_used` 2007.5 MB. **200f:** 41.09 s, peak RAM 3292.0 MB (delta 2750.8 MB, 13.75 MB/f), `cuda_alloc` 2927.0 MB, `cuda_resv` 3008.0 MB, `nvml_used` 3239.5 MB. **300f:** 319.26 s (VRAM spill), peak RAM 4546.8 MB (delta 4006.1 MB, 13.35 MB/f), `cuda_alloc` 4158.4 MB, `cuda_resv` 4238.0 MB, `nvml_used` 4065.5 MB. Incremental growth ~11.6–12.6 MB/f RAM and ~12.3 MB/f VRAM confirms 12.6 MB/f estimate; 200f hits 3.2 GB `NFR-M1` ceiling and 300f spills, setting provisional segment length `<= 150` frames |
| **E-M14** | `spikes/smoke_frozen.py` + `spikes/smoke_frozen.spec` (PB-07, T-I07) | 2026-12-04 | PyInstaller 6.22.3 `--onedir` (`D-13`), no Python on `PATH` (`WindowsApps`/`.venv`/`Python` stripped), synthetic 5x 720p track + 5x 0.42 MP matte | Bundle size **4257.7 MB** (**4.158 GB**). Total elapsed **19.10 s**: EdgeTAM 5f track **8.05 s** (`525.9 MB` peak VRAM), MatAnyone 2 5f matte **3.43 s** (`717.1 MB` peak VRAM), exit 0. Required flags (`P-16`): `multiprocessing.freeze_support()`, `--paths` for editable `EdgeTAM`/`MatAnyone2`, `--collect-data sam2`, `--collect-data matanyone2`, `--collect-data hydra`, `--collect-submodules sam2`, `--collect-submodules matanyone2`, `--collect-binaries torchvision`, `--collect-submodules torchvision`, `--hidden-import timm.models.repvit` |
| **E-M15** | `spikes/bench_edgetam_memory.py --offload-video` (PB-09 follow-up) | 2026-12-05 | EdgeTAM FP32 native-1024 with `offload_video_to_cpu=True`, `offload_state_to_cpu=False` on 100, 200, 300 synthetic 720p JPEG frames | **100f:** 20.17 s, med **6.43 fps** (155.5 ms/f), peak RAM 2728.7 MB (delta 2187.6 MB), `cuda_alloc` 519.7 MB, `cuda_resv` 592.0 MB, `nvml_used` 823.5 MB. **200f:** 43.31 s, med **6.12 fps** (163.3 ms/f), peak RAM 3927.0 MB (delta 3386.2 MB), `cuda_alloc` 551.1 MB, `cuda_resv` 624.0 MB, `nvml_used` 855.5 MB. **300f:** 64.61 s, med **6.13 fps** (163.2 ms/f), peak RAM 5129.2 MB (delta 4588.3 MB), `cuda_alloc` 582.5 MB, `cuda_resv` 654.0 MB, `nvml_used` 885.5 MB. Incremental growth ~12.0 MB/f RAM and ~0.31 MB/f VRAM; 300f stays under 1.0 GB VRAM and 5.13 GB RAM with no speed loss |
| **E-M16** | DaVinci Resolve 21 external matte check (`audit.md`, PB-10 Check 1, T-C01, P-04) | 2026-12-06 | `S1_ramp_1080p24.mp4` + `S1_matte_prores422hq_gray.mov` and `S1_matte_png_seq/` (`00001.png`–`00096.png`) | Both ProRes 422 HQ gray (`Auto` data levels) and PNG 8-bit gray sequence measured **Black = 0, White = 1023** on 10-bit waveform with smooth full-range gradient; 3-frame alignment (0, 48, 95) passed with no offset. ProRes 422 HQ gray confirmed as default (`P-04`) |
| **E-M17** | DaVinci Resolve 21 alpha & timing checks (`audit.md`, PB-10 Check 2, PB-11, T-C02, P-03, FR-M07) | 2026-12-07 | `S1_matte_prores4444_alpha.mov`, `vfr_rot90_*`, `start_offset_*`, `timecode_*` | **T-C02:** `S1_matte_prores4444_alpha.mov` is **usable** (embedded alpha read automatically as `Straight`, no Clip Attributes change needed). **P-03 (VFR):** Resolve read `vfr_rot90_source.mp4` upright (`720x1280`) at `48.000 fps` (`avg_frame_rate`, `96` frames = `2.0 s`), whereas the `r_frame_rate` (`60.000 fps`) CFR matte was `96` frames = `1.6 s` (duration mismatch). **FR-M07:** `timecode_source.mov` and `timecode_matte_prores422hq.mov` both reported Start TC `01:00:00:00`, `24 fps`, `1280x720`, `48` frames |
| **E-M18** | `spikes/bench_edgetam.py` (PB-03) | 2026-12-07 | `C9_person_1080p.mp4` & `C10_4k.mp4`, 60 frames, FP32 native-1024, `offload_video_to_cpu=True` | **C9 (1080p):** init 8.21 s, click 0.440 s, med **158.5 ms/f** (6.31 fps), p95 163.5 ms/f, `alloc` 511.2 MB, `resv` 580.0 MB, `nvml` 2029.8 MB. **C10 (4K):** init 12.49 s, click 0.169 s, med **160.3 ms/f** (6.24 fps), p95 162.6 ms/f, `alloc` 535.2 MB, `resv` 644.0 MB, `nvml` 2093.8 MB (within/faster than `E-M01`) |
| **E-M19** | `spikes/bench_matanyone2.py` (PB-03) | 2026-12-07 | `C9_person_1080p.mp4` & `C10_4k.mp4`, 24 frames, 0.42 MP crop (`860x484`), FP32, 2 warm-ups | **C9:** 2.90 s, avg **0.121 s/f** (8.29 fps), med 0.123 s/f, p95 0.135 s/f, `alloc` 836.0 MB, `resv` 1054.0 MB, `nvml` 2503.8 MB. **C10:** 2.92 s, avg **0.122 s/f** (8.21 fps), med 0.123 s/f, p95 0.134 s/f, `alloc` 836.0 MB, `resv` 1054.0 MB, `nvml` 2503.8 MB (faster than `E-M03` due to zero PNG disk I/O) |
| **E-M20** | `spikes/spike_e2e.py` (PB-03) | 2026-12-07 | `C9_person_1080p.mp4` & `C10_4k.mp4`, 24 frames, 720p proxy, separate track/matte processes (`D-07`) | **C9 (1080p):** decode 0.31 s, click 0.182 s, track 3.83 s (159.7 ms/f, peak 495.9 MB), crop 470x643→470x642, matte 2.58 s (0.107 s/f, peak 646.6 MB), refine 0.020 s, **total 6.74 s (0.281 s/f, 3.56 fps)**. **C10 (4K):** decode 0.84 s, click 0.194 s, track 3.81 s (158.6 ms/f, peak 495.9 MB), crop 1105x1903→492x846, matte 3.27 s (0.136 s/f, peak 816.3 MB), refine 0.018 s, **total 7.94 s (0.331 s/f, 3.02 fps)** (faster than `E-M04` 0.59 s/f) |
| **E-M21** | `spikes/spike_media.py` (PB-03) | 2026-12-07 | `C9_person_1080p.mp4` & `C10_4k.mp4`, 96 frames, FFmpeg 9.1 | **C9 (1080p):** decode CPU 194.6 / CUDA 241.4 / D3D11VA 178.4 / DXVA2 270.1 fps; encode libx264 30.4 fps (1.4 MB) / h264_nvenc 140.6 fps (2.8 MB) / hevc_nvenc 195.8 fps (2.8 MB); matte prores4444 68.4 / prores422hq 52.6 / ffv1 8.4 / x264 30.3 / png 12.0 ms/f. **C10 (4K):** decode CPU 77.4 / CUDA 104.9 / D3D11VA 65.1 / DXVA2 100.1 fps; encode libx264 4.6 fps (10.6 MB) / h264_nvenc 50.8 fps (16.4 MB) / hevc_nvenc 50.6 fps (9.5 MB); matte prores4444 318.6 / prores422hq 212.7 / ffv1 35.5 / x264 178.4 / png 54.9 ms/f. *(>15% slower vs `E-M05` on C10 CPU decode, libx264, ffv1, png, x264_crf12 because C10 has higher bitrate/natural-texture entropy than `E-M05`'s flat B/W test matte)* |
| **E-M22** | `scripts/run_tu06_sleep_test.py` (M0-12, T-U06) | 2026-12-07 | Reference PC, Windows sleep timeout set to 1 minute, `--minutes 10` dummy job via `JobManager` (`SetThreadExecutionState`) | **PASS:** PC stayed awake for the full 10-minute job and released sleep inhibition cleanly on completion; Gate M0 closed (59/59 pytest pass) |
| **E-M23** | `spikes/bench_decode_p02.py` (M1-03, P-02, T-F05) | 2026-12-07 | `C9_person_1080p.mp4` (1920x1080) & `C10_4k.mp4` (3840x2160), 20 random frames, PyAV `19.0.2` (`cp312-abi3` wheel, BSD-3-Clause) vs FFmpeg 9.1 CLI, exact packet PTS | **C9 (1080p):** PyAV 20/20 exact MD5, med **82.4 ms** / p95 **144.0 ms** vs FFmpeg CLI 20/20 exact, med 259.7 ms / p95 475.4 ms (3.15x faster). **C10 (4K):** PyAV 20/20 exact MD5, med **361.7 ms** / p95 **602.5 ms** vs FFmpeg CLI 20/20 exact, med 914.3 ms / p95 1896.8 ms (2.53x faster). PyAV selected for `P-02` |
| **E-M24** | `spikes/bench_proxy_p01.py` (M1-05, P-01, NFR-P3, NFR-D1) | 2026-12-07 | `C9_person_1080p.mp4` (287f, 11.48s) & `C10_4k.mp4` (240f, 10.01s), 720p even-dim `INTER_AREA`, 64 MiB `FrameCache` (~23 frames), 1000 seq drag + 1000 rand jumps + 50 cold misses | **C9:** `ram_only` seq p95 126.27 ms / rand p95 125.19 ms (FAILS 33 ms); `proxy_allintra_x264` gen 0.79 s, 5.67 MB (29.7 MB/min), seq p95 3.66 ms / rand p95 4.14 ms / cold p95 3.83 ms; **`proxy_mjpeg`** gen **0.76 s**, 5.38 MB (**28.1 MB/min**), seq p95 **2.20 ms** / rand p95 **2.07 ms** / cold p95 **1.98 ms**. **C10:** `ram_only` seq p95 526.67 ms / rand p95 577.27 ms (FAILS 33 ms); `proxy_allintra_x264` gen 2.32 s, 10.17 MB (61.0 MB/min), seq p95 7.37 ms / rand p95 8.22 ms / cold p95 7.82 ms; **`proxy_mjpeg`** gen **2.25 s**, 12.46 MB (**74.7 MB/min**), seq p95 **3.05 ms** / rand p95 **3.19 ms** / cold p95 **3.11 ms**. **`proxy_mjpeg` + `FrameCache` selected for `P-01`** |
| **E-M25** | `spikes/bench_tp03_e2e_scrub.py` (M1-08, P-06, T-P03, NFR-P3, NFR-P6) | 2026-12-07 | `C9_person_1080p.mp4` & `C10_4k.mp4`, `QT_QPA_PLATFORM=offscreen`, full `MainWindow` -> `MediaBridge` -> `MediaWorker` -> SHM -> `QImage` `ViewerWidget`, 1000 scrubs (500 seq + 500 rand), 3 warm-ups discarded, `UIStallWatchdog` | **C9 (1080p):** e2e med **8.27 ms** / p95 **10.26 ms** / max 11.66 ms (`QImage` paint med 1.48 ms / p95 1.55 ms), **0** stalls > 100 ms. **C10 (4K):** e2e med **8.76 ms** / p95 **12.69 ms** / max 42.33 ms (`QImage` paint med 1.50 ms / p95 1.95 ms), **0** stalls > 100 ms. Passes `NFR-P3` (<= 33 ms) & `NFR-P6`; **`QImage` path confirmed for `P-06`** |
| **E-M26** | DaVinci Resolve 21 M2-12 audit (`audit.md`, `scripts/generate_m2_resolve_check.py`, `T-C01`, `T-C02`, `T-F02`, `T-F09`) | 2026-12-07 | Real VMT `ExportSession` outputs in `resolve_m2_check/` imported into DaVinci Resolve 21 (`Test 2`) | **`T-C02` PASS:** `C1_alpha_prores4444.mov` auto-detected `Alpha Mode: Straight`, `Data Levels: Auto`, smooth horizontal gradient over `C1_hair.mp4` with no manual tweaks. **`T-C01` PASS:** `C1_matte_prores422hq_gray.mov` (`Data Level: Auto`, 10-bit) and `00001.png` both showed smooth 0–1023 Waveform ramps (PNG folder imported as stills in Resolve; sequence mode previously confirmed in `E-M16`). **`T-F02` PASS (within `NFR-F1` 1-frame tolerance):** `C5_vfr_rot90.mp4` & matte both upright `2160x3840` (`ffprobe`: 77f each at `4800/247` = `19.433 fps`, `3.962 s`); Resolve rounded to `19.000 fps` -> `76` source frames vs `75` matte frames (1-frame end delta `01:00:09:19` vs `01:00:09:20`). **`T-F09` PASS:** `timecode_source.mov` + matte matched 1:1 (`1280x720`, `24 fps`, `48f`, Start TC `01:00:00:00`, aligned at `01:00:10:13`, `11:13`, `12:12`); `start_offset_itsoffset.mp4` (`start_time=2.5s`, 24 real frames) was padded by Resolve to `84f` while VMT exported & aligned all `24` real decoded frames with Start TC `01:00:00:00`. Gate M2 closed |
| **E-M27** | `tests/integration/test_tracker_worker.py` (M3-01..M3-06, `T-P01`, `T-P02`, `T-R01`, `T-R02`, `T-U02`, `P-10`) | 2026-12-07 | Real `TrackerWorker` + `MediaWorker` via `WorkerSupervisor`, EdgeTAM FP32 (`offload_video_to_cpu=True`), 3.2 GB `VramGuard`, `C9_person_1080p.mp4` (59f, two 30f segments with mask hand-off at 29→30) & `C8_overlap.mp4` (30f), stored `catalog.json` frame-0 prompts | **C9 (59f, 2 segs):** prompt **175.4 ms**, med **158.4 ms/f (6.31 fps)**, p95 164.2 ms/f, peak PyTorch **509.8 MB** (<= 1.0 GB), NVML **2469.3 MB** (<= 3.2 GB), 0 lost-track frames, boundary IoU **0.922**, `MaskStore` disk **60.0 KB**. **C8 (30f):** prompt **184.0 ms**, med **160.1 ms/f (6.25 fps)**, p95 163.6 ms/f, peak PyTorch **505.8 MB**, NVML **2469.3 MB**, 0 lost-track frames. Cooperative `track.cancel` <= 1.0 s (`T-U02`), `track.test_oom` (4096 MB) raised `E_OOM_GPU` <= 1.0 s (`T-R02`) with worker alive |
| **E-M28** | `tests/unit/test_scene_cut.py` (M3-08, `P-14`) | 2026-12-07 | Downsampled `160x90` HSV histogram correlation distance (`1 - corr`) & mean abs luma diff (`hist >= 0.55 & luma >= 0.15` or `hist >= 0.75`) on `C11_hardcut.mp4`, `C9_person_1080p.mp4` (`0..119`), and `C10_4k.mp4` (`0..59`) | **C11:** detected exact cut at frame **`60`** (`max_hist=0.991`, `max_luma=0.193`). **C9:** `0` cuts (`max_hist=0.002`, `max_luma=0.027`). **C10 (`0..59`):** `0` cuts (`max_hist=0.018`, `max_luma=0.080`; note `C10` also has a 1-frame black dropout at frame 71). Settled `P-14`: detect, warn, and mark cut ticks on `MaskStateStrip` |
| **E-M29** | `scripts/verify_m3_gate.py` (M3-10, `T-Q01`, `T-P01`, `T-P02`, `T-R01`, `T-R03`, `T-R04`, `T-U02`, `P-10`) | 2026-12-07 | GTX 1650 Ti (driver `610.91`), EdgeTAM FP32 (`offload_video_to_cpu=True`, Windows `sam2._C` OpenCV CC fallback + `fill_hole_area=32` + `clean_binary_mask_u8`), `<= 300`f segments with overlap hand-off, `catalog.json` frame-0 prompts (`C2` 3-pt `[[2282,966],[2250,1450],[2180,480]]`; `C8` 2-pt `[[915,250],[919,496]]`; `C9` 2-pt `[[930,300],[960,750]]`) | **`T-Q01` (all 0 lost-track):** `C1` (162f, 1 seg): **5.97 fps**, 0 lost, 548.2 MB PyTorch / 862.0 MB NVML / 28.77 MB disk; `C2` (507f, 2 segs): **5.69 fps**, 0 lost, IoU **0.9905**, 591.5 MB PyTorch / 906.0 MB NVML / 53.24 MB disk; `C8` (922f, 4 segs): **5.41 fps**, 0 lost, IoUs **0.9980/0.9976/0.9977**, 594.5 MB PyTorch / 930.0 MB NVML / 97.21 MB disk; `C9` (287f, 1 seg): **5.30 fps**, 0 lost, 587.5 MB PyTorch / 902.0 MB NVML / 17.72 MB disk. **`T-P01` (20f `C9`):** min **21.1 ms**, med **78.5 ms**, max **86.4 ms** (`<= 500 ms`). **`T-U02` (10x cancel `C9`):** min **131.6 ms**, med **139.8 ms**, max **224.4 ms** (`<= 1000 ms`). **`T-R03` (3 cycles `C9` 100f):** RAM `114.7 -> 116.7 MB` (**+2.0 MB**), VRAM `169.5 -> 169.5 MB` (**0.0 MB**), 0 leaked PIDs/sessions. **`T-R04` (1800f `C9` loop, 7 segs):** **5.40 fps** (`185.0 ms/f`), 0 lost, PyTorch **594.5 MB** (`<= 1.0 GB`), NVML **930.0 MB** (`<= 3.2 GB`), peak RAM **6161.7 MB** (`<= 10 GB`; seg RAM flat `5188–5196 MB`), disk **49.3 MB** (`<= 500 MB`), boundary IoUs **0.9972–0.9992** |
| **E-M30** | `tests/integration/test_m3_gate.py` (M3-10, `T-I05`, `T-I06`, `T-U01`, `T-U04`) | 2026-12-07 | `QT_QPA_PLATFORM=offscreen`, `MainWindow` + `WorkerSupervisor` on `C9_person_1080p.mp4` and GTX 1650 Ti (`PCI_BUS_ID` pinning) | **`T-I05`/`T-I06`:** `worker_gpu_env` sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` + `CUDA_VISIBLE_DEVICES`; driver `< 560.94` disables AI with exact `docs/07` message; `TrackerWorker` PID verified on GTX 1650 Ti via NVML with `torch` absent from UI `sys.modules`. **`T-U01`:** `UIStallWatchdog` recorded **0** stalls `> 100 ms` during prompt + active tracking + zoom. **`T-U04`:** `taskkill /F /T` mid-track detected & recovered in `<= 2.0 s` with friendly `errors.py` message and clean subsequent prompt + track |
| **E-M31** | `scripts/verify_m4_matting_c1.py` & `tests/integration/test_matting_worker.py` (M4 Batch 1, `M5-01`–`M5-03`, `M5-05`, `D-04`–`D-07`, `T-R02`) | 2026-12-08 | GTX 1650 Ti, `C1_hair.mp4` (1920x1080, 162f & 24f), sequential `MediaWorker -> TrackerWorker -> MattingWorker (MatAnyone 2 FP32, offline local_files_only=True, 0.42 MP crop) -> ExportWorker`, 3.2 GB `VramGuard` | **162f `C1_hair.mp4`:** 1 chunk `[553, 0, 1511, 1080]` -> `610x688` (`0.420 MP`, waste `1.21`), track `27.16 s` (`5.96 fps`), matte total `28.55 s` (`5.67 fps`), med **`133.6 ms/f`**, p95 **`139.6 ms/f`**, peak PyTorch **`718.1 MB`** (`<= 3.2 GB`), post-chunk NVML **`427.5 MB`**, semi-transparent pixels (`0 < alpha < 255`) min **`29,916`** / mean **`39,416`** (`0`: `35,099`, `81`: `40,488`, `161`: `33,898`), ProRes 422 HQ gray fidelity **PASS**; 6 spot-check PNGs saved to `m4_check/`. **24f integration test:** `D-07` mutual exclusion enforced (`GpuWorkerConflictError`), interior crop seams `0` at border, `matte.test_oom` raised `GpuOomError` (`T-R02`) with worker alive, cooperative `matte.cancel <= 2.0 s` |

### 3.2 Researched

| ID | Finding | Source |
|---|---|---|
| **E-R01** | EdgeTAM cannot be exported to ONNX for video: its repo exports only encoder, prompt encoder and decoder (CoreML); SAM 2 memory attention uses complex-number RoPE that ONNX opset 17 cannot express (a real-valued patch scored correlation 0.63, wrong masks); naive tracing of a fixed memory length gives degenerate masks. MatAnyone 2 does have community ONNX exports (fixed 512/1024). Exporting only MatAnyone 2 saves no install size | https://github.com/facebookresearch/EdgeTAM ; https://github.com/basmahalq/sam2-onnx ; https://huggingface.co/PRVSM01/sam2.1-memory-attention-dynamic-ONNX ; https://huggingface.co/zerochocobo/matanyone2_onnx ; https://jameszhao.ai/blog/cpu-video-matting ; https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html |
| **E-R02** | PyTorch 2.9.1+cu126 Windows wheel: 2.58 GB download, 4.10 GB installed, 3.6 GB CUDA libraries; onnxruntime-gpu 0.24 GB (no CUDA payload); PySide6-Essentials 0.22 GB; expected total about 4.4 GB installed, about 2 GB installer (estimates). Installers do not remove `%LOCALAPPDATA%` data | https://download.pytorch.org/whl/cu126/torch/ ; https://pypi.org/pypi/onnxruntime-gpu/json ; https://pypi.org/pypi/PySide6-Essentials/json ; https://v2.tauri.app/develop/sidecar/ ; https://learn.microsoft.com/en-us/microsoft-edge/webview2/concepts/distribution |
| **E-R03** | CUDA EULA Attachment A lists `cudart`, `cublas`, `cublasLt`, `cufft`, `cusparse`, `cusolver`, `curand`, `nvrtc` as redistributable if the application has material additional functionality and only the application accesses them; cuDNN supplement allows runtime `.dll` files. (The digest advised against bundling; unresolved difference, see `11` section 5) | https://docs.nvidia.com/cuda/eula/index.html ; https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html |
| **E-R04** | Licences: EdgeTAM and SAM 2 Apache-2.0 for code and checkpoints; MatAnyone family S-Lab 1.0, non-commercial; HF MatAnyone 2 card has no licence field; SAM 3 custom gated licence; RVM GPL-3.0; several matting models and datasets unlicensed or non-commercial; FFmpeg LGPL vs GPL builds | https://github.com/facebookresearch/EdgeTAM ; https://github.com/facebookresearch/sam2 ; https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt ; https://huggingface.co/PeiqingYang/MatAnyone2 ; https://github.com/facebookresearch/sam3/blob/main/LICENSE ; https://github.com/PeterL1n/RobustVideoMatting/blob/master/LICENSE |
| **E-R05** | Tauri serialises command return values as JSON and warns this slows large data; every 720p RGBA frame is 3.7 MB, so 30 fps is about 110 MB/s through a bridge; Qt paints frames without a bridge at 0.22 GB | https://v2.tauri.app/develop/calling-rust/ ; https://pypi.org/pypi/PySide6-Essentials/json |
| **E-R06** | Test footage: Pexels licence (free, no attribution, no resale of unaltered copies); Xiph clips `FourPeople`, `Johnny`, `KristenAndSara`, `vidyo*` public domain; Netflix 4K clip terms unverified | https://www.pexels.com/license/ ; https://media.xiph.org/video/derf/ |
| **E-R07** | FP16 on TU117 (no tensor cores): a 2026 preprint reports FP16 slower on all 15 CNNs tested (+16% to +279%); a PyTorch issue measured 13.5x slower GEMM. Not independently checked by us, but corroborated by E-M01 | https://arxiv.org/abs/2606.27339 ; https://github.com/pytorch/pytorch/issues/195716 |
| **E-R08** | Windows (WDDM) pages GPU memory silently when VRAM and RAM are oversubscribed instead of returning an out-of-memory error; a third-party test saw a 68x to 1013x throughput collapse. Corroborated by E-M03 (58x) | https://learn.microsoft.com/en-us/windows-hardware/drivers/display/residency-overview |
| **E-R09** | MatAnyone 2 is a human video matting model (35.3M parameters); full-frame 1080p needs 5.47 to 13.67 GB of GPU memory depending on the protocol (authors-reported); MatAnyone-E (31.32M) is about 10x cheaper per frame but has no released weights; authors-reported numbers use A6000/A800 GPUs | https://pq-yang.github.io/projects/MatAnyone2 ; https://arxiv.org/pdf/2610.35724 |
| **E-R10** | EdgeTAM: on-device SAM 2 variant, 16 fps on an iPhone, encoder 33 MB | https://arxiv.org/html/2501.07256v1 ; https://aihub.qualcomm.com/models/edgetam |
| **E-R11** | (Claude's web search, 2026-11-28; page contents summarised, not quoted) DaVinci Resolve: external mattes are normally grayscale clips added through the Media Pool and Color page; ProRes decoding on Windows since 12.5.1; embedded alpha is limited and awkward | https://mixinglight.com/color-grading-tutorials/in-action-working-with-alpha-channels-part-1 ; https://postmagazine.com/Press-Center/Daily-News/2016/Resolve-12-5-1-adds-support-for-ProRes-decode-on.aspx ; https://documents.blackmagicdesign.com/SupportNotes/DaVinci_Resolve_20_Supported_Codec_List.pdf ; https://forum.blackmagicdesign.com/viewtopic.php?p=1141907 |
| **E-R12** | TU117 (GTX 1650 Ti) has no tensor cores; FP16 at twice the FP32 rate in theory; NVENC generation differs between TU117 boards | https://www.techpowerup.com/gpu-specs/geforce-gtx-1650-ti-mobile.c3512 ; https://en.wikipedia.com/wiki/NVENC |
| **E-R13** | Storage practice: proxy-resolution masks, 16 to 32 frame chunks, atomic temp-then-rename writes with retry on `EPERM`/`EACCES`, manifest with chunk SHA-256, content-keyed cache, stale temp sweep after 24 h; budgets 10 GB RAM, 3.5 GB VRAM, 500 MB temp | Research digest section 6 (`00_digest.md`) |
| **E-R14** | Trackers fail after long occlusion or similar objects; recovery methods and span-scoped correction reduce effort | Research digest findings 5 and 6 |
| **E-R15** | PyInstaller one-file mode unpacks to `%TEMP%\_MEIxxxxxx` and does not remove it if the program crashes or is killed | https://pyinstaller.org/en/stable/operating-mode.html |
| **E-R16** | (R-18) Research library reliability: only `licensing_matrix.md`, `other_tools.md` and `hardware_deployment.md` had an independent reviewer; some claims came from search-rendered copies | Research digest section 7 |
| **E-R17** | (PB-06, P-15) Minimum required NVIDIA Windows x86_64 driver versions for CUDA 12.6: `>= 560.76` (CUDA 12.6 GA) and `>= 560.94` (CUDA 12.6 Update 1 and Update 2) | https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html |

### 3.3 Judgment

| ID | Reasoning | Assumptions |
|---|---|---|
| **E-J01** | Use PySide6 rather than the researched Tauri shell: the engine stays Python (E-R01), so Tauri would add Rust, JavaScript and a sidecar; Qt removes the frame-bridge risk (E-R05) for +0.22 GB (E-R02) | Qt viewer meets NFR-P3 (verified in M1) |
| **E-J02** | Separate worker processes with JSON pipes and shared memory: crash isolation, VRAM released on exit, no clashes between two Hydra-based model libraries (the end-to-end spike always used separate processes, E-M04) | Windows shared memory is freed when the last handle closes; message overhead is negligible next to 170 ms/frame |
| **E-J03** | Thresholds chosen without measurement: 100 MB leak tolerance, 15% performance regression, IoU 0.98 regression, 100 ms UI stall, 1 s / 2 s cancel, 50-step undo | Calibrated at M7 through CRs |
| **E-J04** | Tracker RAM estimate: the SAM 2 family loads every frame of a segment as a 1024x1024x3 float32 tensor (12.6 MB each); this is from reading the loader, not from a measurement of this build | Confirmed or corrected by T-R04 |
| **E-J05** | UI layout, shortcuts and message wording | Owner approval is enough to change |
| **E-J06** | Gap analysis of the first build plan (owner review, 2 Dec 2026): work a desktop video tool needs that the first plan omitted (listed in `09`) | The list comes from general engineering experience, not from this project's evidence; each item is confirmed or dropped as its work package completes |

## 4. Change control

### 4.1 When a CR is required
Any change to a decision `D-nn`, a requirement `FR-`/`NFR-`, a pending-decision outcome `P-nn`, a test threshold, a constraint or a licence assumption.

### 4.2 CR template (append to section 8)
```
CR-nn  date  author
Affects:     D-/FR-/NFR-/P-/T- IDs
Current:     what the documents say now
Proposed:    what they should say
Reason:      the problem this solves, in one or two sentences
Evidence:    E-ID(s) of the required class (4.3), with script, arguments, date, raw numbers or URL
Impact:      documents, requirements, tests, milestones affected; effect on other risks
Rollback:    how to return to the current state
Decision:    accepted / rejected, date
```

### 4.3 Required evidence by topic

| Topic | Evidence needed (minimum) |
|---|---|
| Speed | MEASURED on the reference PC with a script in `spikes/` or a test; at least 20 samples or all frames; median and p95; before and after; exact command recorded |
| Memory (VRAM, RAM) | MEASURED peak over a full job, with both PyTorch counters and NVML; the clip and length stated |
| Quality | MEASURED on at least three clips including C9; a numeric metric from `08` section 4 plus visual sign-off by the owner; images saved |
| Compatibility (Resolve, codecs) | Vendor documentation plus a real import or playback test recorded |
| Licence | Primary-source URL, a quotation of under 25 words, and the date read |
| Security, privacy | Primary source or a test showing network and file activity |
| UI wording, layout | Owner approval (JUDGMENT is sufficient) |

Not accepted as sole evidence: blog posts, forum opinions, author-reported numbers from other GPUs, "it should work", or a different clip type than the one affected.

### 4.4 Procedure
1. Write the CR with its evidence. If the evidence does not exist yet, run the measurement first.
2. Check the effect on other IDs by searching the documents for the IDs listed in "Affects".
3. If accepted: update every affected document in one change, update the decision row in section 2, add or update tests in `08`, update `10`, bump the version line in `00`, and add the CR to section 8.
4. If rejected: record it in section 8 with the reason so it is not proposed again without new evidence.

## 5. Decision records

| ID | Alternatives considered | Why this one | Revisit when |
|---|---|---|---|
| D-01 | Replace MatAnyone with an in-house or permissive matting model; ask the authors for a licence | Best measured matting model, non-commercial licence fits a personal tool; no permissive model of comparable quality was found (E-R04). Owner status 2 Dec 2026: may share free of charge later, undecided; the build keeps that option open (`11` section 3.1) | The owner decides to share, sell, or MatAnyone-E / another permissive model is released |
| D-02 | ONNX Runtime (CUDA/DirectML) for both models | EdgeTAM memory attention does not export; exporting one model saves nothing (E-R01) | A working EdgeTAM video export appears |
| D-03 | SAM 2.1 small, EfficientTAM-S, SAM 3; EdgeTAM at 512 to 768 | EdgeTAM measured at 5.8 fps and 0.5 GB with clean licence; smaller internal sizes need hard-coded size changes and diverged on a tiny subject (E-M01, E-M02) | Tracking quality fails on must-track clips, or a retest of 768 on larger subjects shows no quality loss and at least 1.4x speed |
| D-04 | FP16 autocast, INT8 | FP16 measured 1.9x slower, different masks (E-M01); INT8 has no tensor-core benefit on TU117 (E-R07) | Hardware with tensor cores becomes the target |
| D-05 | Larger crops, whole frame, MatAnyone-E | 0.42 MP: 0.31 s/frame, 0.7 GB; 0.94 MP uses the whole GPU; whole frame spills (E-M03) | 4K quality fails (R-01) or MatAnyone-E weights are released |
| D-06 | Allow whole-frame matting when VRAM is large | 17.9 s/frame measured on this GPU (E-M03); full-frame MatAnyone 2 at 1080p needs 5.5 to 13.7 GB depending on the measurement protocol (E-R09) | A GPU with more than about 14 GB becomes a supported target |
| D-07 | Both models resident together | Isolation is cheap; headroom is not needed; paging risk (E-M01, E-M03, E-R08) | Model load time proves too slow for the workflow |
| D-08 | Guided filter on by default; Fast Global Smoother | Measured gain about 2% (E-M07) | 4K shows benefit (T-Q05) |
| D-09 | NVDEC, QSV, D3D11VA decode | CPU fastest on the measured clip (E-M05) | HEVC/10-bit/60 fps clips decode too slowly (R-09) |
| D-10 | x264 only; NVENC only | NVENC 7x faster at about 2x size for similar PSNR; x264 smallest (E-M05) | NVENC unavailable on the target or quality complaints |
| D-11 | ProRes 4444 alpha default; PNG sequence default | Resolve uses grayscale external mattes; 4444 is 3x larger and slower (E-M05, E-R11) | Resolve import test (T-C01) fails |
| D-12 | Tauri + sidecar (research recommendation) | See E-J01 | Qt viewer misses NFR-P3 after tuning, or UI polish needs exceed Qt's reach |
| D-13 | One-file PyInstaller; Tauri bundle; Rust + ONNX | One-file leaves temp folders after crashes (E-R15) | A smaller runtime becomes possible |
| D-14 | Localhost HTTP/gRPC; one process with threads | No server for the user; crash isolation (E-J02) | Message throughput or complexity problems appear in M0/M3 |
| D-15 | Re-encode the source | Owner requirement: unchanged MediaInfo | Never without owner approval |
| D-16 | Single quality | Tracker alone is 0.17 s/frame vs 0.59 s/frame with matting (E-M04) | Draft proves unused |
| D-17 | Store full-resolution alpha | Disk and RAM cost; research recommends proxy masks (E-R13) | Export from stored masks proves too slow |
| D-18 | Adopt 768 | See D-03 | See D-03 |
| D-19 | Coded size; CFR conversion | Editors display rotated frames; frame index alignment (E-M05, E-M08) | Resolve test fails (P-03) |
| D-20 | Whole clip in one segment; custom state hand-off | RAM estimate 22 GB for 1 minute (E-J04); mask prompt is the documented continuation mechanism | T-R04 changes the numbers |

## 6. Pending decisions

| ID | Question | Deciding test | Milestone |
|---|---|---|---|
| P-01 | Proxy format, size and storage (RAM cache or short-lived file) | T-P03 within NFR-D1 (**Settled in M1-05 `E-M24`:** short-lived 720p even-dimension `INTER_AREA` MJPEG `-q:v 4` `.mov` proxy in `sessions\<id>\proxy\` paired with byte-budgeted LRU `FrameCache` — p95 **2.07–3.19 ms** across 1000 seq/rand requests on C9 & C10 vs 33 ms `NFR-P3`, and **28.1–74.7 MB/min** well under 500 MB `NFR-D1`; falls back to direct PyAV + RAM cache if no session dir or projected size exceeds disk cap) | M1 |
| P-02 | PyAV or FFmpeg command line for decode and seek | T-F05, T-P03 (**Settled in M1-03 `E-M23`:** PyAV `19.0.2` `cp312-abi3` wheel selected — 20/20 exact MD5 on C9 & C10 and 2.5x–3.2x faster seek latency than FFmpeg CLI; BSD-3-Clause + LGPL FFmpeg) | M1 |
| P-03 | VFR matte timing policy | T-F02 plus Resolve behaviour (**Settled in M2 `CR-04` (`E-M17`):** CFR (`vfr=false`) exports at exact rational `r_frame_rate`; VFR (`vfr=true`) exports at exact rational `avg_frame_rate` with 1 matte frame per decoded source frame so duration matches Resolve's VFR conform) | PB (measure), M2 |
| P-04 | Matte range tagging and whether ProRes 422 HQ gray stays the default | T-C01 (**Settled in PB-10 `E-M16`:** `Auto` data levels gave 0–1023 full range with smooth gradient and exact alignment; ProRes 422 HQ gray stays default) | PB |
| P-05 | Matting chunk length and overlap | T-Q04, T-Q02 | M5 |
| P-06 | Viewer rendering path (QImage vs `QOpenGLWidget` texture upload) | T-P03 (**Settled in M1-08 `E-M12`, `E-M25`:** `QImage` paint path selected — end-to-end scrub+paint p95 **10.26 ms** on `C9` and **12.69 ms** on `C10` with 0 stalls > 100 ms, well under 33 ms `NFR-P3`) | M1 |
| P-07 | Exact versions, git commits and weight SHA-256 | Environment lock check (`requirements.lock`: Python 3.15.2, EdgeTAM `7711e012a30a2402c4eaab637bdb00a521302c91`, MatAnyone2 `0079197acd6d16a741f71558809c06c586c579e0`, `edgetam.pt` SHA-256 `ED2D4850B8792C239689B043C47046EC239B6E808A3D9B6AE676C803FD8780DF`, MatAnyone2 `model.safetensors` SHA-256 `70D3BF1D85D0AAF2020F9EF3577239F4F83B77C2BA47FCA1EEBAAF872F9AD40F`) | PB (versions, commits), M6 (weights, final pins) |
| P-08 | FFmpeg build for distribution (LGPL or GPL) | `ffmpeg -encoders` on the candidate; `11` section 4 | M6 |
| P-09 | 4K Final target for NFR-P5 | T-P05 | M5 |
| P-10 | Tracker segment length and hand-off quality | T-R04, T-R01, T-Q04 (**Confirmed in M3-10 `E-M29`:** `<= 300`-frame segments with `offload_video_to_cpu=True` & mask hand-off passed 1800-frame `T-R04` across 7 segments at 5.40 fps, 0 lost frames, 594.5 MB PyTorch / 930.0 MB NVML VRAM, 6.16 GB peak RAM, 49.3 MB disk, and 0.9972–0.9992 boundary IoU) | PB (measure), M3 (confirmed) |
| P-11 | Installer tool (NSIS or Inno Setup) | T-I01 | M6 |
| P-12 | Final job resume after an interruption, and multi-preset export in one pass (matting results are not stored, so another preset means another matting run) | T-D08, T-D02 | M5 |
| P-13 | Pixel aspect ratio (anamorphic) policy: pixel dimensions or SAR-adjusted dimensions | T-F07 (**M1-01 verified:** `anamorphic_sar_4_3.mp4` (`640x480`, SAR `4:3`) and `C12_anamorphic.mp4` emit `"anamorphic"` warning and preserve pixel dimensions `display_w == coded_w, display_h == coded_h` for 1:1 matte alignment; SAR-adjusted export remains deferred) | M1 |
| P-14 | Scene-cut handling: detect and warn, split tracking at cuts, or nothing | T-Q01 with clip C11 (**Settled in M3-08 `E-M28`:** detect hard cuts via downsampled HSV histogram distance `>= 0.55` & luma diff `>= 0.15` (or `hist >= 0.75`), warn user, and mark cut ticks on `MaskStateStrip`) | M3 |
| P-15 | Minimum NVIDIA driver version for CUDA 12.6 | NVIDIA release-notes lookup (`E-R17`: Windows x86_64 `>= 560.76` for 12.6 GA, `>= 560.94` for 12.6 Update 1/2), verified at runtime by T-I05 | PB |
| P-16 | How the model libraries (Hydra configuration, package data) are frozen and bundled | T-I07 (`E-M14`: `--onedir`, `freeze_support()`, `--paths` for editable repos, `--collect-data sam2/matanyone2/hydra`, `--collect-submodules sam2/matanyone2/torchvision`, `--collect-binaries torchvision`, `--hidden-import timm.models.repvit`) | PB |
| P-17 | App name and identifiers (data folder, executables, registry keys). **Owner chose to decide later (2 Dec 2026).** Working name VMT; all identifiers come from one module so renaming is cheap; final name needed before M6B-02 | Owner decision | before M6B-02 |

## 7. Deferred (not in v1), with revisit triggers

| Item | Evidence it is worth doing later | Revisit when |
|---|---|---|
| Occlusion and re-entry recovery (Kalman, re-ID, re-prompt) | E-R14 | T-Q01 shows lost tracks on must-track clips, or v1 is done |
| Text prompts (SAM 3) | E-R04 (gated licence, 848M parameters) | Hardware allows and the licence is reviewed |
| EfficientTAM quality tier | E-R04, E-R10 | Hard clips fail with EdgeTAM |
| Bad-frame ranking and span repair | E-R14 | Manual correction proves slow |
| ONNX / DirectML engine | E-R01 | EdgeTAM exports |
| Tauri shell | E-R05 | Qt UI is judged inadequate |
| In-house matting head or MatAnyone-E | E-R09, E-R04 | Weights released or distribution wanted |
| 16-bit alpha, EXR sequences | Research digest finding 10 | A workflow needs them |
| GPU edge filters (wgpu), temporal reprojection | Research digest | R-01 shows softness at 4K |
| Multi-subject in one run | Owner scope | After v1 |

## 8. Change log

| ID | Date | Change | Evidence |
|---|---|---|---|
| CR-00 | 2026-11-28 | **Baseline.** Documents 00 to 14 created from the preparation phase. The following earlier plans were changed during that phase, each by evidence: | |
| CR-00a | | FP16 default to **FP32 only** | E-M01, E-R07 |
| CR-00b | | Tauri + Rust shell to **PySide6** | E-R01, E-R05, E-J01 |
| CR-00c | | ONNX Runtime plan to **PyTorch in v1** | E-R01 |
| CR-00d | | "NVENC unreliable on this GPU" to **NVENC default for video export** | E-M05 |
| CR-00e | | NVDEC decode to **CPU decode default** | E-M05 |
| CR-00f | | Guided filter as a standard stage to **optional, off** | E-M07 |
| CR-00g | | Tracker at 512 to 768 internal size (research) to **native 1024 on a 720p proxy**; 768 not adopted | E-M02 |
| CR-00h | | ProRes 4444 as the matte default to **ProRes 422 HQ gray** | E-M05, E-R11 |
| CR-00i | | Matting on large crops to **crop budget 0.42 MP; whole-frame forbidden** | E-M03 |
| CR-00j | | "MatAnyone can ship" (research assumption) to **personal non-commercial tool** | E-R04 |
| CR-00k | | Tracker over a whole clip to **segments of at most 300 frames** | E-J04 |
| CR-00l | | The research file's VFR recipe (`-vf fps=60`) replaced by the tested recipe | E-M08 |
| CR-01 | 2026-12-02 | **Build plan rewritten at work-package level** (`09`). Added FR-M05, FR-M06, FR-M07, FR-F05, FR-E07, FR-Y08 to FR-Y12, NFR-R2; tests T-F07 to T-F09, T-P06, T-R05, T-D07, T-D08, T-I06, T-I07, T-U06 to T-U08; risks R-24 to R-28; pending decisions P-12 to P-17; pre-build gate PB; test clips C11 and C12 | E-J06 |
| CR-02 | 2026-12-02 | Owner answers: app name decided later (P-17 deferred to before M6B-02); sharing with others undecided (D-01 stands; option kept open by `11` section 3.1, R-29, M0-01 identity rule) | Owner statement |
| CR-03 | 2026-12-04 | **Factory reset & `D:\` containment.** Removed stale pre-reset `C:\` free-disk claim (`16.9 to 18.3 GB`) from `02` §5 and `10` (`R-21`), preserving `E-M09` as historical pre-reset record (new disk baseline to be recorded in `PB-02`/`PB-03`). Added `VMT_DATA_DIR` runtime data-root override (`04` §3/§7, `11` §6–§7; default remains `%LOCALAPPDATA%\VMT\`), `scripts/dev_env.ps1` `D:\Video Masking Project Downloads\` containment (`14` §1), and standardized type-checking on `mypy --strict` (`14` §3). | Owner statement |
| CR-04 | 2026-12-07 | **VFR export frame rate (`P-03`, `FR-E02`, `NFR-F1`, `05` §5).** Changed from unconditionally using `r_frame_rate` to using exact rational `r_frame_rate` for CFR (`vfr=false`) and exact rational `avg_frame_rate` (falling back to `r_frame_rate` only if missing/zero) for VFR (`vfr=true`), with 1 matte frame per decoded source frame (`-fps_mode passthrough`). Resolve 21 (`E-M17`) conformed `vfr_rot90_source.mp4` at `avg_frame_rate` (`48.000 fps`, `2.0 s`), whereas `r_frame_rate` (`60.000 fps`) caused a `1.6 s` duration mismatch. | `E-M17` |

New entries are appended below this line, newest last.
