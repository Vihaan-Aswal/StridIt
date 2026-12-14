# VMT v0.4.0 Release Notes

**Release Date:** 2026-12-14  
**Baseline:** `v0.3.0` (`e7b567f`)  
**Target Hardware:** Windows 10/11 64-bit, NVIDIA GPU (tested on GTX 1650 Ti 4 GB VRAM, FP32, `<= 3276.8 MB` NVML cap)

---

## Highlights

### 1. Multi-Subject Layers (`P6`)
- **Multi-Subject Data Layer & Project v2:** Upgraded `MaskStore` to schema v2 (per-`obj_id` namespaced chunks & index with transparent v1 read compatibility as Subject 1 and lock-free PNG/zlib encoding/decoding), upgraded `MaskUndoStack` with per-layer `obj_id` tagging and clean layer-deletion purging, and upgraded `.vmt.json` to schema v2 with automatic v1 → v2 migration on load/save and crash-safe autosave.
- **Multi-Object AI Tracking & Memory Gating:** Extended EdgeTAM `TrackerWorker` for multi-`obj_id` prompting and propagation (with idempotent `PerceiverResampler.forward_2d` `.reshape()` fallback for `B > 1`), multi-object 300-frame segment-overlap handoff (`collect_handoff_seeds`), and per-object occlusion memory gating (`PerObjectMemoryGate`).
- **Sequential Multi-Layer Matting & Export Scopes:** Threaded `obj_id` through `MatteController` and `ExportController` with `Refine All Layers` (sequential single-warm-`GpuWorker` + SHM matting), `active` / `combined` (`np.maximum` union before edge finishing & de-fringe) / `separate` (per-layer sanitized files/folders with collision dedup and Windows reserved-name guards) export scopes, cumulative `FR-E04` disk-space preflight, and full Batch Render Queue routing (`refine_all_layers=True` for `combined`/`separate` jobs).
- **Layers UI & Cached Multi-Color Viewer Overlays:** Added `LayersPanel` (add/delete/rename/select/visibility/lock/color swatch), active-layer badge in `TimelineWidget`, locked-layer edit guards, single-composite `ViewerWidget.set_frame(..., inactive_masks=...)`, cached inactive-layer overlays preserving dirty-rect brush performance, and bit-identical LUT fill compositing.

### 2. Synchronized Audio Playback (`P12`)
- **Bounded-RAM PyAV Audio Decoder:** Added `src/vmt/pipeline/audio.py` (`AudioTrackReader`) opening source clips read-only (`FR-M04`) on a dedicated single-thread-owned `av.Container`, resampling to 48000 Hz stereo `int16` with sample-accurate seeking, non-zero `start_time` handling, and graceful silent fallback on video-only/corrupt inputs.
- **`QAudioSink` A/V Sync & Transport Controls:** Added `src/vmt/app/audio_player.py` (`AudioPlayer` with `<= 8 MiB` lock-protected PCM ring, `_seek_epoch` stale-PCM discard, instant producer wakeup, immediate exit on video-only clips, and `<= 0.5 s` teardown), 1x forward audio-clock sync in `PlaybackController` (wall-clock fallback for reverse/shuttle/muted/headless), transport Mute (`Ctrl+M`) + Volume slider persisted via `core/config.py`, and Windows `QT_MEDIA_BACKEND=windows` packaging (`windowsmediaplugin.dll` kept, `ffmpegmediaplugin.dll` + orphaned Qt FFmpeg DLLs excluded).

### 3. CMX 3600 EDL & DaVinci Resolve / FCP XML Marker Export (`P12`)
- Added `src/vmt/pipeline/markers.py` and `File -> Export Markers...` (`MarkerExportDialog`) to atomically export Scene Cuts, Flagged Flicker, and Locked Keyframes as NDF SMPTE timecode CMX 3600 EDL (`|C:ResolveColor...|M:...|D:1|`) or FCP7/Resolve `xmeml` XML, with per-kind counts displayed in the dialog.

---

## Verification Summary (`E-M53`)
- **Static & Unit/Integration Suite:** `ruff format --check`, `ruff check`, `mypy --strict` (155 files) all exit `0`; split `pytest` **`373` parallel + `3` serial watchdog = `376` passed**; **3x consecutive quiet `serial_watchdog` runs** all exit `0` (`0` stalls `> 100 ms`).
- **Real-GPU 2-Subject `C8` Verification:** 24/24 tracked & matted for both subjects, `IoU = 0.0 / 0.0` separation, same GPU PID, peak NVML **`1551.0 MB`** (`<= 3276.8 MB`), `0` leaked PIDs.
- **10-Clip SHM M7 Regression (`C1`–`C10`):** **10/10 PASS** (`all_passed=True`), `0` lost & `min_iou=1.0` on all `must_track` clips (`C1`, `C2`, `C8`, `C9`), `C10` lost `50` (`CR-11`), max NVML **`1557.3 MB`** (`<= 3276.8 MB`).
- **Empty-Cache Frozen `VMT.exe` Verification:** **PASS** (`ok=true`, `ui_torch_loaded=false`, `ui_workers_loaded=false`, `c_drive_untouched=true`, `0` leaked PIDs, unified `--worker-role gpu` smoke `23.486 s`, peak NVML **`1450.4 MB`**, `fidelity_ok=true`).
- **Portable Bundle & Checksum:**
  - Unpacked `dist\VMT`: **`4,689,246,697 B` (`4472.0 MiB` / `4.3672 GiB <= 4.40 GiB`)** — `+2.5 MiB` vs `v0.3.0` (`windowsmediaplugin.dll` + `Qt6Multimedia.dll` present; `0` `ffmpegmediaplugin.dll` or Qt FFmpeg DLLs).
  - Portable ZIP `VMT-0.4.0-win64-portable.zip`: **`2,946,614,209 B` (`2810.1 MiB` / `2.7442 GiB <= 2.75 GiB`)** — `+1.2 MiB` vs `v0.3.0`.
  - **SHA-256:** `0E83FAC47F4E9BE32294BE07B2C41BCFA4B1F043834CFDA67C087EBB7B34C783`
