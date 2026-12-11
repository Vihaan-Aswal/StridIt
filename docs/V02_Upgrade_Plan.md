# VMT v0.2 Upgrade Plan

- **Branch:** `v0.2` (branched from `main` at `gate-m7` / `5e950a4` — `v0.1.0` stays completely untouched)
- **Date:** 2026-12-11
- **Target Hardware:** Intel i5-10300H, 16 GB RAM, NVIDIA GTX 1650 Ti 4 GB VRAM (compute 7.5, FP32 only per `D-04`, `<= 3.2 GB` NVML cap per `NFR-M1`)
- **Status:** Draft for owner review (no `src/`, `tests/`, `packaging/`, or `scripts/` edits yet)

---

## 1. Owner Goals for v0.2

1. **Faster masking & zero annoying waits:** Make tracking, matting, and exporting noticeably faster on GTX 1650 Ti (4 GB) and eliminate the 20–30 s cold-start wait on the first click.
2. **Higher masking & edge quality:** Cleaner hair, motion, and 4K edges on the same hardware, plus effortless bad-frame discovery and repair.
3. **Overall app snappiness & polish:** Smooth brushing, zooming, scrubbing, cancelling, and UI transitions with zero UI hiccups or stuck states.
4. **Better space efficiency:** Safely shrink the portable `dist\VMT` bundle (without breaking PyTorch/CUDA DLLs) and reduce temporary session disk usage; unify model folder UX.
5. **Cleaner, more maintainable code:** Split overgrown modules (`main_window.py`), centralize UI/job state transitions, and enforce static type safety across IPC boundaries.
6. **Faster, better tests:** Fast everyday CPU test loop (`<= 20 s`) separated from serialized GPU tests, zero flaky fixed sleeps, and stronger regression coverage.

---

## 2. Measured Baseline Snapshot (`v0.1.0` / `gate-m7`, 2026-12-11)

### 2.1 Codebase Size Hotspots (`src/vmt/`)

| File | Lines | Notes |
|---|---:|---|
| `src/vmt/app/main_window.py` | **2,992** | **4.7×** larger than next file; mixes UI shell, playback, prompt/brush, undo, tracking, matting, export, project I/O, and cancel state |
| `src/vmt/workers/matting.py` | 638 | `MatAnyone2Matter` + `MattingWorker` |
| `src/vmt/app/viewer.py` | 638 | `ViewerWidget` + full-frame `_compose_overlay_image` |
| `src/vmt/pipeline/matting.py` | 624 | Crop planner, chunking, overlap crossfade, paste-back |
| `src/vmt/workers/tracker.py` | 587 | EdgeTAM `TrackerWorker` |
| `src/vmt/pipeline/mask_store.py` | 502 | Chunked `VMK1` binary + soft-alpha store |
| `src/vmt/pipeline/exporter.py` | 445 | Streaming FFmpeg export session |
| `src/vmt/pipeline/sourceinfo.py` | 431 | FFprobe / input compatibility policy |
| `src/vmt/core/models.py` | 403 | Offline weight verification + HTTP `Range` downloader |
| `src/vmt/core/supervisor.py` | 369 | `WorkerSupervisor` + GPU mutual exclusion |
| `src/vmt/core/jobs.py` | 364 | `JobManager` + `SleepInhibitor` |

### 2.2 Test Suite Baseline (`tests/`)

- **Full suite:** `200/200` PASS in **`5m 9s` (`309 s`)** (`E-M43`).
- **Unit suite (`tests/unit/`):** `142` tests in **`20 s`** — slowest test is `test_vram_guard_refuses_when_free_vram_below_need_plus_margin` at **`5.20 s`** (26% of the entire unit suite, purely from importing `torch` in-process).
- **Integration suite (`tests/integration/`):** `58` tests in **`~289 s` (93.5% of total runtime)**.
- **Markers:** Only **`6`** `@pytest.mark` annotations exist across 51 test files; `pyproject.toml` defines `gpu`, but most GPU integration tests are unmarked.
- **Fixed sleeps:** **`29`** `time.sleep(...)` calls across 13 test files (top: `test_m7_cancel_and_matting_audit.py`: 5, `test_jobs.py`: 3, `test_harness.py`: 3, `test_m7_matting_ui_and_cancel.py`: 3).

### 2.3 Frozen Bundle Disk Breakdown (`D:\Video Masking Project Downloads\build\dist\VMT\_internal\`)

Total `dist\VMT` = **`4865.7 MB` (`4.75 GB`)**; `VMT-0.1.0-win64-portable.zip` = **`2984.6 MB` (`2.91 GB`)**.

| Entry | Size (MB) | % of Bundle | Audit Finding |
|---|---:|---:|---|
| `torch\` (`torch\lib\` = `3856.0 MB`) | **3,907.3** | **80.3%** | `torch_cuda.dll` (`1011.3`), `cublasLt64_12.dll` (`507.2`), `cudnn_engines_precompiled64_9.dll` (`490.1`), `torch_cpu.dll` (`291.8`), `cusparse64_12.dll` (`274.3`), `cudnn_adv64_9.dll` (`269.4`), `cufft64_11.dll` (`264.5`), `cusolver64_11.dll` (`131.9`), `cudnn_ops64_9.dll` (`120.6`), `cublas64_12.dll` (`100.0`), `cusolverMg64_11.dll` (`80.7`), `curand64_10.dll` (`60.3`), `cudnn_heuristic64_9.dll` (`54.2`), `nvrtc64_120_0*.dll` (`87.5`). Python subdirs: `_inductor` (`10.9`), `distributed` (`5.5`), `_dynamo` (`5.2`), `testing` (`5.0`). |
| `bin\` (`ffmpeg.exe` `220.4` + `ffprobe.exe` `220.2`) | **440.5** | **9.1%** | **Huge safe win:** Two full static `gyan.dev` binaries duplicate every codec library twice. |
| `cv2\` (`cv2.pyd` `86.3` + `opencv_videoio_ffmpeg510_64.dll` `39.3`) | **125.6** | 2.6% | `opencv_videoio_ffmpeg510_64.dll` (`39.3 MB`) is unused (VMT uses PyAV + bundled FFmpeg). |
| `PySide6\` | **93.3** | 1.9% | Includes unused `opengl32sw.dll` (`19.7`), `translations\` (`6.8`), `Qt6Quick.dll` (`6.4`), `Qt6Qml.dll` (`5.1`), `Qt6Pdf.dll` (`4.4`) = **~42.4 MB** unused. |
| `scipy\` + `scipy.libs\` | **70.0** | 1.4% | **Zero runtime imports** in `src/vmt/`, `EdgeTAM`, or `MatAnyone2` (only 1 unused CoreML benchmark script in `EdgeTAM`). |
| `av.libs\` | **64.1** | 1.3% | Required for PyAV decoding (`P-02`). |
| `numpy.libs\` + `numpy\` | **26.3** | 0.5% | Required. |
| `torchvision\` + `PIL\` | **28.6** | 0.6% | Required. |
| `hf_xet\` | **9.1** | 0.2% | Unused (VMT is 100% offline `HF_HUB_OFFLINE=1` and downloads via `urllib.request`). |
| Duplicate OpenSSL (`libcrypto-3.dll` `5.7` + `libssl-3.dll` `1.2`) | **6.9** | 0.1% | Duplicates alongside `libcrypto-3-x64.dll` (`7.1`) + `libssl-3-x64.dll` (`1.3`). |

### 2.4 Performance, Quality & Reliability Baselines (`v0.1.0`)

| Evidence | Metric | Measured `v0.1.0` Baseline |
|---|---|---|
| `E-M25` | Scrub e2e (`T-P03`) | `C9` p95 **`10.26 ms`**, `C10` 4K p95 **`12.69 ms`**, `0` stalls `> 100 ms` |
| `E-M29` | Draft tracking (`T-Q01`, `T-P01`, `T-R04`) | `C1` `5.97 fps`, `C9` `5.30 fps`, first click med **`78.5 ms`**, 1800f `5.40 fps` / `930.0 MB` NVML |
| `E-M32` | MatAnyone 2 (`T-Q04`, `T-P05`) | `C1` `0.42 MP`: **`5.06 fps`** / `1169.5 MB` NVML; `0.94 MP`: **`2.01 fps`** / `2683.5 MB` NVML |
| `E-M37` | 10-clip regression (`T-Q02`, `T-Q03`) | `10/10` PASS, `0.346–0.631 s/f`, max NVML **`1265.5 MB`**, repeat-run **`IoU >= 0.9989`** |
| `E-M38` | `T-P06` / `T-P04` / `T-D04` | Cold 24f preview **`33.73 s`** (`<= 40 s`); full 287f `C9` Final **`0.628 s/f`** (`<= 0.65 s/f`); 1-min 4K disk **`87.32 MB`** (`<= 500 MB`) |
| `E-M42` | 120-min soak (`T-R05`) | `355` cycles, `0` crashes, RAM **`+22.4 MB`**, NVML **`+0.0 MB`**, `0` thermal slowdowns |
| `E-M43` | Frozen `VMT.exe` (empty caches) | Cold launch **`0.578 s`**, 24f GPU E2E **`28.90 s`** (`track 12.68 s`, `matte 10.57 s`, `export 1.87 s`), **`1351.6 MB`** NVML, `0` leaks |

---

## 3. Agent's Own Audit Findings & Critical Evaluation

Direct inspection of `src/`, `tests/`, and `dist\VMT\_internal\` uncovered **five high-impact issues** not yet on the draft list, plus honest ROI critiques of proposed items:

### 3.1 New High-Impact Discoveries
1. **4K / 1080p Soft-Alpha Downscale-Then-Upscale Quality Loss (`main_window.py` L2224–2233 & L2461–2466):**
   - Today, `Refine Matte` computes full-resolution `full_alpha` (e.g., `3840x2160`), then **downscales it to 720p proxy resolution** (`store.width x store.height`) to store in `MaskStore`. When the user clicks `Export`, `start_export()` **upscales that 720p alpha back up to 4K via `cv2.INTER_CUBIC`** — discarding up to **89% of 4K hair/edge detail**!
   - **Fix (`v0.2-B`):** Store **crop-resolution alpha + crop bounding box** (never full 4K frames on disk, so `T-D04` stays `<= 80 MB`) and paste-back to full resolution during `Export` while keeping 720p cached alpha only for viewer display. This yields an immediate, dramatic jump in 1080p and 4K edge sharpness on the exact same GPU.
2. **Full-Frame Overlay Recomputation on Every Brush Mouse-Move (`viewer.py` L56–128, L562):**
   - `mouseMoveEvent()` calls `self._rebuild_composite()` on every mouse-move event during a brush drag, which runs `_qimage_to_rgb_array()` (`convertToFormat(RGB888)` + full copy) and recomputes `_compose_overlay_image()` across all **921,600 pixels** of the 720p frame — even though `apply_brush_segment()` already returns `seg_roi: DirtyRoi`!
   - **Fix (`v0.2-B`):** Cache the decoded base RGB NumPy array once in `set_frame()`, and recomposite **only `seg_roi`** during brush drags (`10–50×` less CPU per mouse event).
3. **Matting Disk Round-Trips & Per-Frame GPU Stalls (`workers/matting.py` L314–329, `workers/media.py` L233–234):**
   - Every matting frame currently does: `MediaWorker` JPEG encode -> disk -> `MattingWorker` JPEG decode -> GPU -> `torch.cuda.synchronize()` -> synchronous NVML query -> PNG encode -> disk -> `MainWindow` PNG decode -> paste-back -> `MaskStore` PNG encode.
   - **Fix (`v0.2-B`):** Stream crops/alphas via SHM (or bounded RAM ring buffer), remove per-frame `torch.cuda.synchronize()` & NVML polling (sample NVML every N frames / chunk end), and use pinned-memory `non_blocking=True` transfers + async paste/write.
4. **Safe ~420–500 MB Bundle Trim Without Touching PyTorch CUDA DLLs:**
   - Because `torch\` is `80.3%` (`3.91 GB`) of the bundle and `torch_cuda.dll` PE-links eagerly against CUDA runtime DLLs, blindly deleting `torch\lib\*.dll` risks crashing `import torch`.
   - Instead, **~420–500 MB** can be removed with near-zero risk by: (a) switching `bin\` from duplicate static `full` FFmpeg (`440.5 MB`) to whichever of `gyan.dev` `release-essentials` (static) or `release-full-shared` gives the smallest `bin\` footprint while passing `ffmpeg -encoders` (`prores_ks`, `h264_nvenc`, `libx264`, `ffv1`, `png`) and `verify_fidelity`, (b) excluding unused `scipy` (**70.0 MB**), (c) excluding `opencv_videoio_ffmpeg510_64.dll` (**39.3 MB**) via `opencv-python-headless` or spec filter, (d) excluding unused `PySide6` (`opengl32sw.dll`, `Qt6Quick`, `Qt6Qml`, `Qt6Pdf`, `translations` — **~42 MB**), and (e) excluding `hf_xet` (**9.1 MB**) + duplicate OpenSSL (**6.9 MB**).
5. **Test Suite Imbalance (`93.5%` time in unmarked integration tests):**
   - Marking all GPU tests `@pytest.mark.gpu`, mocking `torch` in `test_vram_guard_refuses_when_free_vram_below_need_plus_margin` (`5.20 s` -> `< 0.05 s`), replacing `29` fixed `time.sleep()` calls with `wait_until()`, and enabling `pytest-xdist` (`-n auto -m "not gpu"` + `--dist loadgroup` for GPU) cuts everyday dev verification from **`5m 9s` -> `~10–15 s`**.

### 3.2 Honest Critique of Proposed Items

| Proposed Item | Verdict | Rationale |
|---|---|---|
| **`MatAnyone-E` spike** (`Shuyun-Wang/MatAnyone-E`) | **HIGH ROI (`v0.2-A` spike)** | MMLab@NTU Non-Commercial License matches `D-01`. Uses Sparse Memory Propagation (SMP) + distilled lightweight decoder specifically to cut high-res matting latency/memory. Must prove faster/equal-or-better quality in FP32 on GTX 1650 Ti (`C1`/`C2`/`C9`/`C10`) before adopting via formal CR. |
| **Background tracker pre-warming** | **HIGH UX ROI (`v0.2-B`)** | Eliminates the 20–30 s first-click wait. Must be triggered only when idle + `ai_ready`, instantly cancellable (`cancel_event`), and strictly obey `D-07` (stop cleanly if user clicks Refine Matte). |
| **Overlapped GPU matting + CPU FFmpeg export** | **HIGH ROI (`v0.2-B`)** | Hides `ExportWorker` encoding time (`16 s` on `C9`, `~45 s` on 4K) behind `MattingWorker` GPU chunks while keeping `D-07` (only one GPU worker). |
| **PyTorch CUDA DLL stripping** | **SKIP / HIGH RISK** | `torch_cuda.dll` imports `cublas`/`cudnn`/`cufft`/`cusparse`/`cusolver`/`curand` at DLL load. Only attempt if proven via `dumpbin /dependents` + empty-cache `verify_m6_frozen.py`. Safe non-torch trims already save ~420–500 MB. |
| **Batch render queue** | **DEFER to v0.3** | Low ROI vs scope risk for v0.2; much cleaner to build after `MainWindow` is split into controllers and the streaming pipeline stabilizes. |

---

## 4. Three Gated Batches (`v0.2-A`, `v0.2-B`, `v0.2-C`)

### Batch `v0.2-A` — Architecture, Typed IPC, Fast Test Loop, & `MatAnyone-E` Spike

**Scope:**
1. **Split `main_window.py` (`2,992` -> target `< 1,000` lines):** Extract focused controllers under `src/vmt/app/controllers/`:
   - `TrackController` (prompting, segmented propagation, span re-tracking, gap fill)
   - `MatteController` (24f preview, full refine, chunk-local re-matte, `D-07` hand-off)
   - `ExportController` (dialog wiring, streaming/auto-matte export, fidelity check)
   - `EditController` (brush/eraser commits, undo/redo, lock/clear/copy-neighbor)
   - `ProjectController` (save/open/relink, 60 s autosave)
   - Centralize job/UI transitions in an explicit `UiJobState` state machine (`IDLE`, `PREWARMING`, `TRACKING`, `MATTING`, `EXPORTING`, `CANCELLING`) so stuck-button bugs become structurally impossible.
2. **Typed IPC Payloads (`src/vmt/core/ipc_schemas.py`):** Replace ad-hoc `dict[str, Any]` command/event payloads with frozen dataclasses (`to_dict()` / `from_dict()`) checked by `mypy --strict`.
3. **Fast, Deterministic Test Suite:**
   - Add `pytest-xdist` (MIT, log in `docs/11`), mark all GPU tests with `@pytest.mark.gpu` + `@pytest.mark.xdist_group("gpu")`.
   - Replace all `29` fixed `time.sleep()` calls with a shared `tests/helpers.py` `wait_until(pred, timeout=...)` helper.
   - Mock `torch` in the unit `VramGuard` test (`5.20 s` -> `< 0.05 s`).
   - Document fast loop (`pytest -n auto -m "not gpu"`) vs full serialized GPU suite (`pytest -n auto --dist loadgroup`).
4. **`MatAnyone-E` Benchmark Spike (`spikes/bench_matanyone_e.py`):**
   - Run isolated FP32 comparison of `MatAnyone-E` vs `MatAnyone 2` on GTX 1650 Ti across `C1`, `C2`, `C9`, `C10` at `0.42 MP` and `0.94 MP`: measure `s/frame`, peak NVML VRAM, and save side-by-side edge spot-checks to `D:\Video Masking Project Downloads\reports\matanyone_e_spike\`. Log raw numbers as `E-M44`.

**Exit Gate `v0.2-A`:**
- `ruff check`, `ruff format --check`, `mypy --strict` PASS.
- Fast CPU test loop (`pytest -n auto -m "not gpu"`) completes in **`<= 20 s`** with `0` failures.
- Full `pytest` suite (CPU + GPU) `100%` PASS with zero regressions vs `v0.1.0`.
- `E-M44` logged with clear adopt/defer recommendation for `MatAnyone-E`.

---

### Batch `v0.2-B` — Speed, Streaming Pipeline, Full-Res Alpha, & Viewer Snappiness

**Scope:**
1. **Background Cancellable Tracker Pre-Warming:** On clip open (when `ai_ready`), spawn & load `TrackerWorker` in the background with `cancel_event` (`D-07` safe; aborts cleanly on clip close or Refine Matte). Target: first-click prompt `< 1.0 s` after clip open.
2. **Zero-Disk Matting Crop/Alpha Streaming & GPU Micro-Optimizations:**
   - Stream matting crops from `MediaWorker` -> `MattingWorker` and soft alphas out via SHM (eliminating `matte_N/in/*.jpg` and `matte_N/out/*.png` disk round-trips).
   - Remove per-frame `torch.cuda.synchronize()` and per-frame NVML polling from `MatAnyone2Matter.run_chunk()`; use pinned-memory `non_blocking=True` H2D/D2H transfers.
3. **Full-Resolution Soft-Alpha Preservation for Export:**
   - Fix the `4K -> 720p -> 4K` downscale/upscale quality loss by storing **crop-resolution alpha + crop bounding box** (never full 4K frames on disk, keeping `T-D04 <= 80 MB`) and pasting to full resolution during `Export` while keeping 720p alpha cached for viewer display.
4. **Overlapped GPU Matting + CPU FFmpeg Export:**
   - During Final export, pipeline chunk `N` paste-back + `ExportWorker` encoding on CPU while `MattingWorker` runs chunk `N+1` on GPU (strictly maintaining `D-07` single GPU worker).
5. **Chunk-Local Re-Matting After Brush Edits:**
   - Track dirty frames after brush/eraser edits so `Refine Matte` only re-runs affected matting chunks instead of the entire clip.
6. **Dirty-Rect Brush Compositing in `ViewerWidget`:**
   - Cache decoded base RGB array once per `set_frame()` and recomposite only `seg_roi` (`DirtyRoi`) during brush/eraser drags.

**Exit Gate `v0.2-B`:**
- `T-P04` (`C9` 287f Final e2e): **`<= 0.45 s/frame`** (improved from `0.628 s/f` in `E-M38`).
- `T-P06` (24f preview): pre-warmed **`<= 15 s`**, cold **`<= 30 s`** (improved from `33.73 s`).
- `T-P03` scrub & brush drag p95: **`< 8 ms`**, `0` UI stalls `> 100 ms` (`T-U01`).
- `T-D04` 1-min 4K peak `sessions\` disk: **`<= 80 MB`** (improved from `87.32 MB`).
- Peak NVML VRAM **`<= 3.2 GB`** (`NFR-M1`), `T-Q03` repeat-run `IoU >= 0.98`, full `pytest` PASS.

---

### Batch `v0.2-C` — Quality, Safe Bundle Trimming, UX Polish, & `v0.2.0` Release

**Scope:**
1. **`MatAnyone-E` Integration (Conditional on `v0.2-A` `E-M44`):** If `MatAnyone-E` clearly beats `MatAnyone 2` in eager FP32 on GTX 1650 Ti (faster, equal/better edges, NVML `<= 3.2 GB`), draft formal CR in `docs/12_Evidence_and_Decisions.md`, update `docs/11_Compliance_and_Packaging.md`, pin SHA-256 in `models.json`, make **`MatAnyone-E` the default** behind `Matter`, and keep **`MatAnyone 2` as a selectable fallback** in Settings.
2. **Motion-Adaptive Crop Tightening & Seed Mask Cleanup:** Tighten crop margins/splitting on fast-motion clips (`C2`) and apply morphological seed-mask hygiene before matting.
3. **Timeline Flicker / Bad-Frame Markers (`T-Q02` UX):** Surface `> 20%` mask-area jump flags directly on `MaskStateStrip` with `"Next / Prev Flagged Frame"` navigation shortcuts for rapid review/repair.
4. **Safe Bundle Trimming (`packaging/vmt.spec` & `scripts/build_release.ps1`):**
   - Switch bundled FFmpeg/FFprobe to whichever of `gyan.dev` `release-essentials` (static) or `release-full-shared` gives the smallest `bin\` footprint while passing `ffmpeg -encoders` (`prores_ks`, `h264_nvenc`, `libx264`, `ffv1`, `png`) and `verify_fidelity`.
   - Exclude unused `scipy` (`70 MB`), `opencv_videoio_ffmpeg` (`39.3 MB`), unused `PySide6` (`opengl32sw.dll`, `Qt6Quick`, `Qt6Qml`, `Qt6Pdf`, `translations` ~42 MB), `hf_xet` (`9.1 MB`), and duplicate OpenSSL (`6.9 MB`).
   - Target: `dist\VMT` **`<= 4.40 GB`** (down from `4.75 GB`), `VMT-0.2.0-win64-portable.zip` **`<= 2.75 GB`** (down from `2.91 GB`).
5. **UX Polish:**
   - Unified canonical `models\` folder UX in `ModelManagerDialog` (explicit `"Open Models Folder"` + clean status without confusing fallback paths).
   - `"Reveal in Explorer"` action after export completion.

**Exit Gate `v0.2-C` (Release `v0.2.0`):**
- Clean `scripts\build_release.ps1 -Clean -CreateZip` + empty-cache `scripts\verify_m6_frozen.py` PASS (`0` leaks, `C:\` untouched, `fidelity_ok=true`, NVML `<= 3.2 GB`).
- Full 10-clip `scripts/run_m7_regression.py` PASS (`0` lost on `must_track`, `T-Q03` `IoU >= 0.98`, visual sign-off on 4K `C10` & hair `C1` improvements).
- `ruff check`, `ruff format --check`, `mypy --strict`, and full `pytest` PASS.
- `docs/12_Evidence_and_Decisions.md`, `docs/10_Risk_Register.md`, `CHANGELOG.md`, `TASKS.md`, `docs/RELEASE_NOTES_v0.2.0.md`, and `VMT_Journal.md` updated.

---

## 5. Non-Negotiable v1 Invariants Preserved in v0.2

- **Hardware & VRAM:** GTX 1650 Ti 4 GB reference PC; `<= 3.2 GB` NVML VRAM cap (`NFR-M1`); FP32 only (`D-04`, no FP16/INT8); single GPU worker at a time (`D-07`); no whole-frame matting (`D-06`).
- **Boundaries & Identity:** UI (`src/vmt/app/`) never imports `workers/`, `torch`, `edgetam`, `sam2`, or `matanyone2` (`test_boundaries.py`); app name and all identifiers live exclusively in `src/vmt/core/identity.py` (`P-17`).
- **Offline & Containment:** Zero outbound network/telemetry outside user-triggered model downloads (`FR-Y06`); strict `D:\` containment (`scripts\dev_env.ps1`, `portable.json`, zero `C:\` writes); source videos strictly read-only (`FR-M04`); atomic `.partial -> fsync -> os.replace` writes.
- **Evidence & CR Discipline:** No accepted decision (`D-01`–`D-20`) or threshold is altered without a formal CR and measured `E-Mnn` evidence in `docs/12_Evidence_and_Decisions.md`; dependency licenses verified in `docs/11_Compliance_and_Packaging.md` before adding any package (no GPL/AGPL in VMT's Python process).
