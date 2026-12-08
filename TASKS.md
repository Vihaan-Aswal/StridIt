# VMT Task List

Authoritative work-package definitions, dependencies, and gates live in `docs/09_Build_Plan.md`.

## Pre-Build Gate (PB)

- [x] **PB-01**: Repository, `.gitignore`, `pyproject.toml`, commit conventions, task list, changelog
- [x] **PB-02**: Reproducible environment (`.venv`, lock file, pinned versions & git commits, `P-07`)
- [x] **PB-03**: Re-run and record baselines under the lock (`E-M18`–`E-M21`)
- [x] **PB-04**: Collect test footage (`C1`, `C2`, `C5`, `C8`–`C12`, `S1`), `catalog.json`, and frame-0 overlays
- [x] **PB-05**: Working name adopted and all identifiers isolated in `src/vmt/core/identity.py` (`P-17`)
- [x] **PB-06**: Minimum NVIDIA driver for CUDA 12.6 documented with release-notes URL (`P-15`)
- [x] **PB-07**: Frozen-app smoke test (`T-I07`, `P-16`, `R-24`, `E-M14`)
- [x] **PB-08**: Qt viewer latency prototype (`P-06`, `R-03`, `E-M12`)
- [x] **PB-09**: Tracker memory growth at 100, 200 and 300 frames (`P-10`, `R-19`, `E-M13`)
- [x] **PB-10**: Resolve import test (`T-C01`, `T-C02`, `P-04`, `E-M16`, `E-M17`) — **PASS**
- [~] **PB-11**: VFR / offset / timecode check (`P-03`, `FR-M07`, `E-M17`) — Resolve VFR `avg_frame_rate` vs `r_frame_rate` duration mismatch & TC `01:00:00:00` recorded; same-timeline visual alignment deferred to `M1-02`/`M2` (`T-F02`, `T-F09`)
- [x] **PB-12**: Hardware/driver/disk/VRAM check design (`T-I05`, `R-29`)
- [x] **PB-13**: Input-diversity sample set (`R-27`) — generated in `D:\Video Masking Project Downloads\footage\samples\`

## Milestones

- [x] **M0**: Platform skeleton (`M0-01`–`M0-13` implemented; Gate M0 closed: `T-D01`, stub `T-D02`, `T-D06`, and manual 10-min `T-U06` `E-M22` all PASS; 59/59 pytest pass)
- [x] **M1**: Media core and viewer (`M1-01`–`M1-12` implemented; Gate M1 closed: `T-F04`, `T-F05`, `T-F07`, `T-P03` `E-M25`, and `T-U07` all PASS; `P-01`, `P-02`, `P-06`, `P-13` settled)
  - `M1-01`–`M1-04`: `SourceInfo`, `FrameIndex`, PyAV `19.0.2` (`P-02`, `E-M23`), `FrameDecoder` (`T-F05` 50/50 exact MD5)
  - `M1-05`–`M1-06`: byte-budgeted LRU `FrameCache`, `P-01` MJPEG proxy (`E-M24`) + `ProxyService`, `MediaWorker` (`src/vmt/workers/media.py`)
  - `M1-07`–`M1-12`: `MediaBridge` (coalesced non-blocking IPC), `ViewerWidget` (`P-06` `QImage`), `PlaybackController`, `TimelineWidget`, `MainWindow` open/close/drop + `T-F04` source guard, `InspectorPanel` warnings, `T-U07` HiDPI (100%–200%)
- [x] **M2**: Export pipeline (`M2-01`–`M2-13` implemented; Gate M2 closed: `T-F01`, `T-F02`, `T-F03`, `T-F06`, `T-F08`, `T-F09`, `T-D02`, `T-D03`, `T-D05`, `T-D07`, `T-C01`, `T-C02` all PASS; `P-03` settled via `CR-04`; `E-M26` recorded; 104/104 pytest pass)
  - `M2-01`, `M2-04`, `M2-06`, `M2-07`, `M2-09`: `MATTE_PRESETS`, size/time estimator, `CR-04` VFR `avg_frame_rate` / CFR `r_frame_rate` rule (`P-03` settled), destination/overwrite validation (`T-D07`), `FR-E04` free-space preflight (`T-D05`), and `verify_fidelity` (`src/vmt/pipeline/{presets,fidelity}.py`)
  - `M2-02`, `M2-03`, `M2-05`, `M2-08`, `M2-10`: streaming FFmpeg `ExportSession` with atomic `.partial` writes, full-range 0–255 levels, timecode carry-over (`T-F09`), range export (`T-F08`), NVENC/x264 composite + ProRes 4444 alpha video with audio copy (`T-F06`), all 5 matte presets (`T-F01`, `T-F02`), 10-bit HLG `C6` (`T-F03`), and mid-export `ENOSPC` cleanup (`T-D03`)
  - `M2-11`, `M2-13`, UI: `ExportWorker` (`src/vmt/workers/export.py`), `ExportDialog` (`src/vmt/app/export_dialog.py`), `MainWindow` `Ctrl+E` + `JobManager` + `SleepInhibitor` + progress/cancel (`<= 2 s`), concise Inspector container label, and `T-D02` mid-export `taskkill` + orphan/partial sweep
  - `M2-12`: DaVinci Resolve 21 audit (`audit.md`, `E-M26`) verified `T-C01`, `T-C02`, `T-F02` (within 1-frame tolerance), and `T-F09`
  - *Follow-up (non-blocking, M5/UI polish):* Surface an Inspector warning badge when a source has a non-zero `start_time` offset (e.g., `-itsoffset` clips where Resolve pads container duration).
- [x] **M3**: Tracker worker (`M3-01`–`M3-11` implemented & verified; Gate M3 closed: `T-Q01`, `T-P01`, `T-P02`, `T-R01`, `T-R02`, `T-R03`, `T-R04`, `T-I05`, `T-I06`, `T-U01`, `T-U02`, `T-U04` all PASS; `E-M27`–`E-M30`, `P-10` & `P-14` settled; 131/131 pytest pass)
  - `M3-01`, `M3-02`, `M3-03`, `M3-04`, `M3-05`, `M3-06`: SHA-256 weight verifier (`src/vmt/core/models.py`), 3.2 GB FP32 `VramGuard` (`src/vmt/workers/vram_guard.py`), chunked `packbits+zlib` `MaskStore` (`src/vmt/pipeline/mask_store.py`), 300-frame overlap segment planner (`src/vmt/pipeline/segments.py`), and EdgeTAM `TrackerWorker` (`src/vmt/workers/tracker.py`, `E-M27`: `C9` 6.31 fps / 509.8 MB VRAM / 0.922 boundary IoU, `C8` 6.25 fps / 505.8 MB VRAM, `T-R02` OOM & `T-U02` cancel pass)
  - `M3-07`, `M3-08`, `M3-09`, `M3-11`: Scene-cut detector (`src/vmt/pipeline/scene_cut.py`, `E-M28`, `P-14` settled), `ViewerWidget` 6 display modes + widget-to-image prompt coords (`src/vmt/app/viewer.py`), `MaskStateStrip` `ai`/`locked`/`lost`/`scene_cuts` (`src/vmt/app/timeline.py`), `ToolsPanel` + `M3-09` hardware gate (`src/vmt/app/tools_panel.py`), and `MainWindow` interactive prompt/track/export wiring (`src/vmt/app/main_window.py`)
  - `M3-10`: Gate M3 verification (`scripts/verify_m3_gate.py`, `tests/integration/test_m3_gate.py`, `E-M29`, `E-M30`): `T-Q01` (`C1`/`C2`/`C8`/`C9` 0 lost-track, 5.71–6.21 fps), `T-P01` (max 86.4 ms), `T-U02` (max 224.4 ms), `T-R03` (+2.0 MB RAM / 0.0 MB VRAM / 0 leaks), `T-R04` (1800f, 5.40 fps, 594.5 MB PyTorch / 930.0 MB NVML, 49.3 MB disk, `P-10` confirmed), `T-I05`/`T-I06`, `T-U01` (0 stalls > 100 ms), `T-U04` (`<= 2 s` kill recovery)
- [x] **M4**: Interactive editor (`M4-01`–`M4-08` implemented & verified; Gate M4 closed: `T-Q06`, `T-U03`, `T-U05` PASS; `E-M31`, `E-M34`; 161/161 pytest pass; final manual `Fill Mask Gaps` re-check deferred to Gate M6 live testing)
  - *Headless matting core & `MattingWorker` (`E-M31`):* Implemented crop planner, 0.42 MP budget (`D-05`), `D-06` whole-frame ban, waste-based chunking/splitting, optional guided filter (`D-08`), and seam-free full-res paste-back (`src/vmt/pipeline/matting.py`); added lossless 8-bit soft-alpha `alpha_chunk_*.vmk` support to `MaskStore` (`src/vmt/pipeline/mask_store.py`); implemented offline FP32 `MatAnyone2Matter` + `MattingWorker` (`src/vmt/workers/matting.py`, wired lazily in `src/vmt/workers/__main__.py`); verified 162-frame `C1_hair.mp4` sequential GPU pipeline (`5.67 fps` total / `133.6 ms/f` med, `718.1 MB` peak PyTorch VRAM, `E-M31`).
  - *Batch 1 (Correction engine, Brush/Eraser, Undo/Redo, & Prompting UX):* Implemented continuous capsule brush/eraser rasterization with radial cosine feathering, stroke point sampling, and bounded ROI-patch `MaskUndoStack` (`src/vmt/pipeline/mask_edit.py`, `MaskStore.delete_alpha`); collapsed `Point (+)` / `Point (−)` into single `Point (+/−)` with disappearing-stroke prompting, zoom-scaled brush cursor, Size/Hardness sliders, and `B`/`E`/`[`/`]`/`Ctrl+Z`/`Ctrl+Y` shortcuts in `ToolsPanel`, `ViewerWidget`, and `MainWindow` (`tests/unit/test_m4_mask_edit.py`, `tests/integration/test_m4_corrections.py`).
  - *Batch 2 (Span re-tracking, Range ops, `.vmt.json` project/autosave, Shortcuts dialog):* Implemented `compute_correction_span` (`M4-02`, `src/vmt/pipeline/segments.py`) + `"Track Span"` (`Shift+T`) stopping at nearest `locked` keyframes or scene cuts (`P-14`) with selective `delete_alpha` on overwritten frames (`T-Q06`, `E-M34`); undoable `BatchMaskEdit` range operations (`clear_frame_mask`, `copy_mask_from_neighbor`, `clear_masks_in_range`, `fill_mask_gaps_in_range`, `M4-05`); `.vmt.json` project save/load/relink with head+tail 4 MB SHA-256 media matching and crash-safe autosave (`M4-06`, `src/vmt/pipeline/project.py`, `T-U05`); and `ShortcutsDialog` (`M4-07`, `src/vmt/app/shortcuts_dialog.py`, `?`/`F1`, `,`/`.`/`J`/`K`/`L`/`Ctrl+S`/`Ctrl+Shift+S`).
- [x] **M5**: Matting & Final jobs (`M5-01`–`M5-09` implemented & verified; Gate M5 closed: `T-P04`, `T-P05`, `T-R01`, `T-R02`, `T-R03`, `T-Q04`, `T-Q05` all PASS; `P-05` & `P-09` settled; `E-M32`–`E-M33`; 144/144 pytest pass)
  - *Batch 2 (UI + Export wiring & multi-clip GPU verification):* Added `Refine Matte (Final)` + `Standard (0.42 MP)` / `High Detail (0.94 MP)` selector in `ToolsPanel` (`M3-09` gated), true 0–255 soft-alpha compositing across all 6 `ViewerWidget` modes, `"refined"` state in `MaskStateStrip`, `Final` vs `Draft` quality selector in `ExportDialog`, and `MainWindow` `D-07` tracker-to-matting hand-off + cooperative cancel + auto-matting Final export (`tests/integration/test_m5_ui.py`). Verified on real GPU via `scripts/verify_m5_gate.py` (`C1` 0.42 vs 0.94 MP, `C2` 507f 11-chunk boundaries, `C10` 4K 60f export, `T-R03` 3-cycle `0.0 MB` VRAM leak, spot-check PNGs in `m5_check\`).
- [ ] **M6**: Compliance & packaging (`M6A-01` to `M6B-07`)
- [ ] **M7**: Hardening & release (`M7-01` to `M7-06`)
