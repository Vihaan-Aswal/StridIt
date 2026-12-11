# VMT v0.3 Upgrade Plan — Compositing Quality, Zero-Wait Switching, Tougher Tracking, & Pro Roto

- **Branch:** `v0.3` (branched from `main` after `v0.2.0` release `21fe842` / `b9c616e`)
- **Status:** Locked for execution on branch `v0.3`
- **Baseline:** `VMT v0.2.0` (`E-M44`–`E-M48`, `CR-09`, `MatAnyone-E` sole matter)
- **Target Hardware:** Intel i5-10300H, 16 GB RAM, NVIDIA GTX 1650 Ti 4 GB VRAM (Turing compute 7.5, FP32 only per `D-04`, `<= 3.2 GB` NVML cap per `NFR-M1`, single loaded GPU model per `D-07`)

---

## 1. Measured `v0.2.0` Baseline Snapshot

| Dimension | `v0.2.0` Measured Baseline | Evidence |
|---|---|---|
| **Largest `src/vmt/` Modules** | `main_window.py` (`1,093` L), `workers/matting.py` (`771` L), `matte_controller.py` (`771` L), `viewer.py` (`723` L), `mask_store.py` (`712` L), `track_controller.py` (`688` L), `pipeline/matting.py` (`653` L), `edit_controller.py` (`590` L), `workers/tracker.py` (`587` L) | Live audit (2026-12-11) |
| **Test Suite (`60` test files)** | Fast CPU unit (`pytest -n 2 -q tests\unit`): **`165/165` PASS in `19 s`**; Full suite (`-n 2 --dist loadgroup`): `222/223` (`T-U01` grazes `100.4 ms` under `-n 2` CPU contention, passes `0` stalls standalone in `22 s`) | `E-M48` |
| **Bundle & Startup** | `dist\VMT` = **`4,469.4 MB` (`4.36 GB`)**; `VMT-0.2.0-win64-portable.zip` = **`2,808.8 MB` (`2.74 GB`)**; UI cold launch **`0.470 s`** (`ui_torch_loaded=false`); GPU worker cold load **`7.86 s`** | `E-M47`, `E-M48` |
| **End-to-End Speed (`C9` 287f Final)** | **`138.67 s` (`0.483 s/f`)** (`track 73.18 s`, `matte + overlapped export 64.25 s`, NVML `1436.3 MB`) | `E-M46` |
| **24f Preview (`T-P06` `C9`)** | Cold **`23.19 s`**, pre-warmed **`17.71 s`** (`first_click 0.208 s`, `track 6.51 s`, `matte 11.14 s` — cold `MattingWorker` spawn + PyTorch/CUDA/Hydra load dominates) | `E-M46` |
| **4K `Ultra 2.07 MP` (`C10`)** | `1576x1312` (`2.07 MP`), `load 7.86 s`, `run 12.68 s` (**`0.528 s/f`**), NVML **`865.2 MB <= 3276.8 MB`** | `E-M48` |
| **Viewer & Storage** | Brush dirty-rect p95 **`0.189 ms`** (`0` stalls `> 100 ms`); 1-min 4K peak `sessions\` disk **`77.42 MB`** (`2.67 MB` `MaskStore`, `0.00 MB` active matte disk) | `E-M46` |
| **10-Clip Regression (`M7`)** | **`10/10` PASS**, `0` lost on all `must_track` clips, `T-Q03` `min_iou = 1.0`, max NVML **`1572.7 MB`** (`C10` still has `166` lost frames after 1-frame black dropout at f71) | `E-M48` |

---

## 2. Evaluation of Proposed Upgrades (Critique, Refine, or Defer)

### A. Foreground Color Decontamination (De-Fringing) — **ADOPT (`v0.3-A`)**
- **Design:** Clean-room NumPy/OpenCV multi-level blur-fusion foreground color estimator (inspired by Forte ICIP 2021 *Approximate Fast Foreground Colour Estimation*) applied **strictly inside the subject's `CropBox`** (zero extra VRAM, CPU-only).
- **Insertion Points:**
  - `src/vmt/pipeline/compositing.py` (new focused module): `estimate_foreground_rgb(rgb_crop, alpha_crop, levels=5)` + `apply_edge_finishing(alpha_u8, feather_px, choke_px, gamma)`.
  - `src/vmt/app/viewer.py`: optional live preview toggle (`De-fringe Preview` in Display/Inspector) applied only when viewing `Alpha / Checkerboard / Solid BG` modes on the 720p proxy.
  - `src/vmt/app/controllers/export_controller.py`: applied per-frame on the native crop before writing `composite` or `alpha_video` (ProRes 4444 RGBA) frames.
- **Budget:** Target `<= 15 ms/f` on 1080p crop / `<= 45 ms/f` on 4K crop (runs on CPU inside the already-overlapped export thread, so it hides behind GPU matting).

### B. Real-Time Non-Destructive Edge Controls (`Feather`, `Choke`, `Matte Gamma`) — **ADOPT (`v0.3-A`)**
- **Design:** Store `edge_feather_px: float = 0.0` (`0–20 px`), `edge_choke_px: float = 0.0` (`-10..+10 px`), `matte_gamma: float = 1.0` (`0.25–4.0`), and `defringe_enabled: bool = False` in `VmtProject` (`.vmt.json`, backward-compatible defaults) and `MainWindow` state.
- **Viewer Cost:** Applied via OpenCV (`cv2.GaussianBlur`, `cv2.erode`/`cv2.dilate`, 256-entry LUT for gamma) on the 720p proxy mask in `ViewerWidget` (`< 2 ms`, keeping `T-P03 < 8 ms` and `T-U01` `0` stalls `> 100 ms`).
- **Export:** Applied identically at full/native crop resolution during export (scaling `feather_px`/`choke_px` proportionally from proxy to full resolution) **without re-running `MatAnyone-E`**.

### C. Unified Persistent `GpuWorker` (Eliminate `Track -> Matte` Cold-Spawn Wait) — **ADOPT WITH FORMAL CR (`v0.3-B`)**
- **Problem:** In `E-M46`, `T-P06` pre-warmed 24f preview takes `17.71 s` because switching from `TrackerWorker` to `MattingWorker` kills the Python/PyTorch process and spawns a brand-new one (`~7–8 s` for `import torch` + CUDA context init + Hydra).
- **Design:** Introduce a single persistent `GpuWorker` (`role = "gpu"`) that hosts both `track.*` and `matte.*` handlers while **strictly obeying `D-07`**:
  - Keeps `torch` + CUDA context warm across the entire session.
  - Before loading `MatAnyone-E` (or switching back to `EdgeTAM`), explicitly unloads the active model, calls `gc.collect()` + `torch.cuda.empty_cache()`, and asserts via `VramGuard` NVML check that VRAM dropped before loading the next model.
  - **Formal CR (`CR-10`) required:** Update `D-07` wording from *"separate GPU worker processes"* to *"single persistent GPU worker process with strict single-model-loaded mutual exclusion and NVML-verified unload before switch"* (retaining crash isolation from the PyTorch-free UI process and `MediaWorker`/`ExportWorker`).
- **Expected Gain:** Drops `T-P06` pre-warmed 24f preview from **`17.71 s`** -> **`<= 11–12 s`** (`-5–6 s` on every `Track -> Matte` switch).
- **Risk Guard:** Must pass a 5-cycle `EdgeTAM -> MatAnyone-E -> EdgeTAM` VRAM leak test (`T-R03`: `<= 10 MB` NVML delta, `<= 3.2 GB` peak) before closing `v0.3-B`.

### D. Training-Free Occlusion & Distractor Memory Gating on EdgeTAM — **SPIKE FIRST, ADOPT IF MEASURED WIN (`v0.3-B`)**
- **Design:** Clean-room motion/confidence/presence-aware memory gating (inspired by SAMURAI / DAM4SAM concepts — **zero** copied NC-ND code) on top of EdgeTAM's existing weights:
  - Track a lightweight Kalman/EMA bounding-box prior + mask-area/logit-confidence gate during `propagate_in_video`.
  - When a frame is a black-frame dropout (like `C10` f71) or a sudden confidence/IoU collapse, **skip adding it to EdgeTAM's conditioning memory bank** so the tracker recovers cleanly on the next valid frame instead of losing the subject for the remaining 166 frames.
- **Gate:** Must be benchmarked on `C1`, `C2`, `C8`, `C9`, `C10` (`E-M49`): adopt only if it cuts `C10` lost frames dramatically (`166` -> `< 15`) with **zero regressions** on `C1`/`C2`/`C8`/`C9` (`0` lost, `T-Q03 IoU >= 0.98`, `< 5%` speed overhead).

### E. Pro Roto & Export Workflow — **TRIAGE (Adopt High-ROI, Defer Bloat)**

| Candidate | Decision | Honest Rationale |
|---|---|---|
| **Drag-Rectangle Box Prompting** | **ALREADY EXISTS** (`v0.2.0`) | Audited `viewer.py` (`box_prompted` signal) & `tools_panel.py` (`box_btn`). In `v0.3-A`, polish it with a `R` shortcut + live box dimensions tooltip instead of rebuilding it. |
| **One-Click "Lock & Re-Track Span"** | **ADOPT (`v0.3-A`)** | High daily roto value: after brushing/fixing a bad frame, one button/shortcut (`Shift+R`) locks the frame and runs span-limited re-track to the nearest locked keys/scene cuts. |
| **Straight vs. Premultiplied Alpha Export** | **ADOPT (`v0.3-A`)** | Trivial to wire in `exporter.py` + `ExportDialog` for ProRes 4444 (`alpha_video`) and PNG sequences; pairs directly with Foreground Color Decontamination for DaVinci Resolve / Fusion / After Effects. |
| **16-Bit PNG Sequence Export** | **ADOPT (`v0.3-A`)** | Low effort (`uint16` scaled `alpha * 257` via `cv2.imwrite` or FFmpeg `gray16be` / `rgba64be`); zero new dependencies. |
| **OpenEXR (`.exr`) Sequence Export** | **DEFER (`v0.4+`)** | Requires `OpenEXR`/`Imath` or `OPENCV_IO_ENABLE_OPENEXR` build verification + linear color-space management; 16-bit PNG + 10-bit ProRes 422 HQ / 4444 already cover 99% of Resolve workflows. |
| **Batch Render Queue** | **DEFER (`v0.4+`)** | Adds significant UI/state complexity (`QueueDialog`, multi-clip session management); solo single-clip workflow is already fast with overlapped export. |
| **Multi-Subject Layers** | **DEFER (`v0.4+`)** | Requires `MaskStore` schema v2 (multi-`obj_id`), per-layer timeline strips, and multi-pass matting; belongs in its own dedicated `v0.4` milestone. |
| **Audio Playback in Viewer** | **DEFER (`v0.4+`)** | Requires Qt Multimedia / `sounddevice` A/V sync clock; rotoscoping is primarily visual and exported audio is already stream-copied losslessly (`T-F06`). |

### F. Engineering, CI & Distribution Polish — **ADOPT (`v0.3-C`)**
- **Fix `T-U01` xdist contention cleanly:** Run GPU/watchdog tests in a dedicated serial pytest marker/invocation or exclude `T-U01` from `-n 2` parallel CPU workers so full CI is 100% deterministic.
- **GitHub Actions CPU CI (`.github/workflows/ci.yml`):** Automated `ruff format --check`, `ruff check`, `mypy --strict`, and `pytest -n 2 tests/unit` on every push/PR (Windows runner, CPU-only, `< 3 min`).
- **Inno Setup Installer & `P-17` Readiness:** Verify `packaging/vmt_installer.iss` compiles cleanly when Inno Setup is present, and keep `src/vmt/core/identity.py` ready for final brand name swap.

---

## 3. Agent's Own Audit Findings & Critical Evaluation

Direct inspection of the `v0.2.0` repo uncovered 4 concrete improvements not in the initial list:

1. **Retire Legacy Disk-Based Matting IPC (`media.crop_chunk` / `matte.run_chunk`):**
   - `workers/matting.py` (`771` L) and `matte_controller.py` (`771` L) still carry ~200 lines of legacy disk-based JPEG/PNG matting code (`matte_N/in/*.jpg`, `matte_N/out/*.png`) that is only hit if a chunk exceeds `MAX_SHM_CHUNK_BYTES` (which never happens for 32-frame chunks even at `Ultra 2.07 MP`: `32 × 2.07M × 3 B = 198 MB`). Raising/verifying `MAX_SHM_CHUNK_BYTES` and removing the dead disk branch cuts ~200 lines of duplicate code across `matting.py`, `matte_controller.py`, and `media.py`.
2. **`MaskStore` Thread-Safety Lock:**
   - Currently `handle_supervisor_event` calls `win._mask_store.put_mask(...)` on the Supervisor's background reader thread while `MainWindow._on_frame_ready()` calls `get_mask()` / `get_alpha()` on the UI thread. Adding a `threading.RLock()` inside `MaskStore` eliminates any potential Windows `os.replace` / index-cache race during live tracking or matting.
3. **Deduplicate `main_window.py` Forwarding Boilerplate:**
   - `main_window.py` (`1,093` L) still has ~150 lines of one-line forwarding methods (`def foo(self): return self.ctrl.foo()`). Keep only public methods used by tests/signals and trim internal-only forwards if safe.
4. **`box_btn` Already Exists — Polish Instead of Rebuild:**
   - As noted above, `ViewerWidget` already implements drag-rectangle box prompting (`box_prompted`). Don't spend a work package rebuilding it; just add a `R` keyboard shortcut and subtle size overlay.

---

## 4. Phased Delivery Plan & Exit Gates (`v0.3-A`, `v0.3-B`, `v0.3-C`)

- **Implementation Notes (Locked):**
  - **16-Bit PNG Precision:** Run `apply_edge_finishing` in `float32` right before quantizing to `uint16` for 16-bit PNG exports so feathered/gamma edges have smooth 16-bit gradients without 8-bit banding (stored base alpha in `MaskStore` remains 8-bit).
  - **De-Fringe + Alpha-Mode Order & Defaults:** Run 2-pass blur-fusion foreground estimation (`r=90` coarse -> `r=6` fine, scaled proportionally to crop size) on un-multiplied RGB *first*, and only premultiply (`RGB * alpha`) at the final step when `Premultiplied` is selected. Default ProRes 4444 (`alpha_video`) to **Premultiplied** (DaVinci Resolve default) and PNG sequences to **Straight**, with a user toggle for both.
  - **Shortcut Audit:** Verify `R` (Box prompt) and `Shift+R` (Lock & Re-Track Span) against `shell_builder.py` / `shortcuts_dialog.py` for zero collisions.

### Batch `v0.3-A`: Pro Compositing Quality & Roto Ergonomics
1. `src/vmt/pipeline/compositing.py`: Clean-room multi-level blur-fusion Foreground Color Decontamination (crop-local, CPU-only) + non-destructive `Feather`, `Choke`, and `Matte Gamma` filters.
2. `ViewerWidget` + `InspectorPanel` + `VmtProject` (`.vmt.json`): Live edge-finishing sliders (`< 2 ms` on 720p proxy) + `De-fringe Preview` toggle + `.vmt.json` persistence.
3. `ExportDialog` + `exporter.py` + `export_controller.py`: Bake edge finishing + foreground decontamination on export, add **Straight vs. Premultiplied Alpha** option, and add **16-bit PNG Sequence** preset.
4. One-click **"Lock & Re-Track Span"** (`Shift+R`), `Box` tool `R` shortcut, and `MaskStore` `RLock` thread-safety.
- **Exit Gate `v0.3-A` (`E-M49`):**
  - Edge-finishing viewer update `< 2 ms` p95 (`T-P03 < 8 ms`, `T-U01` `0` stalls `> 100 ms`).
  - Foreground decontamination `<= 15 ms/f` (1080p crop) / `<= 45 ms/f` (4K crop), `0 MB` extra VRAM.
  - Visual comparison PNGs on `C1` hair & `C10` 4K proving halo/fringe removal on dark & bright backgrounds.
  - `ruff`, `mypy --strict`, and unit + integration tests PASS.

### Batch `v0.3-B`: Unified Persistent `GpuWorker` & Occlusion-Aware Tracking
1. Draft & log **`CR-10`** (`D-07` single persistent `GpuWorker` with NVML-verified model unload).
2. Implement `GpuWorker` (`src/vmt/workers/gpu.py`), wire `TrackController` + `MatteController` + `WorkerSupervisor`, and retire redundant disk-based matting IPC if safe.
3. Benchmark clean-room **motion/confidence memory gating** on EdgeTAM (`C1`, `C2`, `C8`, `C9`, `C10`) and adopt if it passes the zero-regression gate.
- **Exit Gate `v0.3-B` (`E-M50`):**
  - `T-P06` pre-warmed 24f preview **`<= 12.0 s`** (down from `17.71 s` in `E-M46`).
  - 5-cycle `EdgeTAM -> MatAnyone-E -> EdgeTAM` VRAM leak test (`T-R03`): **`<= 10 MB`** NVML delta, peak NVML **`<= 3.2 GB`**.
  - `C10` lost frames reduced (`166` -> `< 15`) with **`0` lost** on `C1`/`C2`/`C8`/`C9` and `T-Q03 IoU >= 0.98`.

### Batch `v0.3-C`: CI, Reliability, Packaging & `v0.3.0` Release
1. Fix `T-U01` xdist contention cleanly (separate serial marker/group).
2. Add `.github/workflows/ci.yml` (Windows CPU CI: `ruff`, `mypy --strict`, `pytest -n 2 tests/unit`).
3. Verify `packaging/vmt_installer.iss` readiness, bump `APP_VERSION = "0.3.0"`, rebuild portable ZIP, run empty-cache `verify_m6_frozen.py` + 10-clip `run_m7_regression.py` (`E-M51`), and draft `docs/RELEASE_NOTES_v0.3.0.md`.
- **Exit Gate `v0.3-C` (`E-M51`):**
  - `dist\VMT <= 4.40 GB`, `VMT-0.3.0-win64-portable.zip <= 2.75 GB`, empty-cache frozen `VMT.exe` PASS (`0` leaks, `C:\` untouched).
  - 10/10 M7 regression PASS, `ruff` + `mypy --strict` + full `pytest` PASS, owner live walkthrough PASS.

---

## 5. Non-Negotiable Invariants (Carried From v1 & v0.2)
- `GTX 1650 Ti 4 GB` target, `<= 3.2 GB` NVML cap (`NFR-M1`), FP32 only (`D-04`), single loaded GPU model (`D-07` / `CR-10`).
- Strict `D:\` containment (zero `C:\` writes), offline-first (`FR-Y06`), non-GPL Python process (`docs/11_Compliance_and_Packaging.md`).
- `src/vmt/app/` never imports `workers/`, `torch`, `edgetam`, `sam2`, or `matanyone_e` (`test_boundaries.py`).
- All identifiers in `src/vmt/core/identity.py` (`P-17`), atomic writes, read-only source videos (`FR-M04`).
- Any decision/threshold change requires a formal CR + measured `E-Mnn` evidence in `docs/12_Evidence_and_Decisions.md`.
