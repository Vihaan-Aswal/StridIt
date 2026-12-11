# VMT v0.2.0 Release Notes (Draft)

- **Version:** `0.2.0` (`branch: v0.2`)
- **Date:** 2026-12-11
- **Target Hardware:** Windows 10/11 x64, NVIDIA GTX 1650 Ti (4 GB VRAM, compute 7.5, FP32 only per `D-04`, `<= 3.2 GB` NVML cap per `NFR-M1`)
- **License Notice:** Non-commercial use only (`D-01`, S-Lab License 1.0 for `MatAnyone-E` and `MatAnyone 2`; Apache-2.0 for `EdgeTAM`).

## Highlights

### 1. Faster Masking, Zero-Disk Matting, & Overlapped Export (`v0.2-B` + `v0.2-C`)
- **Background Tracker Pre-Warming:** Opening a clip asynchronously warms EdgeTAM in the background (`UiJobState.PREWARMING`), dropping first-click latency to **`~0.20 s`** while cancelling cleanly on clip close, exit, or `Refine Matte` (`D-07` strict single GPU worker).
- **Zero-Disk Shared-Memory Matting & GPU Micro-Optimizations:** Matting crops and soft alphas stream directly through `ShmChunkBuffer` (`media.crop_chunk_shm` / `matte.run_chunk_shm`) with pinned-memory `non_blocking=True` transfers and periodic NVML polling (`NVML_SAMPLE_EVERY = 16`), eliminating `matte_N/` temporary JPEG/PNG disk round-trips (`0.00 MB` active matte disk; 1-min 4K peak `sessions\` disk reduced from `87.32 MB` to **`77.42 MB`**).
- **Overlapped GPU Matting + CPU FFmpeg Export:** Final export pipelines finished matting chunks to `ExportWorker` on CPU concurrently while the GPU mattes the next chunk, cutting full 287-frame 1080p Final end-to-end time by **`~23%`** (`180.25 s` -> **`~138 s`**).
- **Chunk-Local Re-Matting:** Brush/eraser edits mark only affected frames dirty so `Refine Matte` re-mattes only the touched chunk(s) (with 4-frame overlap seeding).

### 2. Higher Quality: `MatAnyone-E` Default, `Ultra / Native (2.07 MP)` Tier, & Full-Res 4K Export (`CR-09`)
- **`MatAnyone-E` Default Matter:** Adopted `MatAnyone-E` as the default matting engine (with **`MatAnyone 2`** retained as a selectable fallback in `File -> Settings...`), delivering **`1.37–1.71×`** faster High Detail (`0.94 MP`) matting with **`1.0–1.35 GB` lower NVML VRAM** (`E-M44`).
- **`Ultra / Native (2.07 MP)` Quality Tier:** Available with `MatAnyone-E` for crisp individual hair strands and 4K edges within the `<= 3.2 GB` NVML cap (automatically capped at `0.94 MP` if `MatAnyone 2` fallback is selected).
- **Native Crop-Resolution Soft-Alpha Preservation:** `MaskStore` now stores native crop-resolution soft alpha + `CropBox` (`CODEC_CROP_ALPHA_PNG = 3`) alongside 720p viewer alpha, eliminating the `4K -> 720p -> 4K` downscale-then-upscale blur during Final export.
- **Seed-Mask Hygiene & Motion-Adaptive Crop Tightening:** Automatic largest-CC + interior hole fill before matting (skipping locked brush-edited frames) removes EdgeTAM pinholes/specks, while tighter waste splitting (`1.65`) improves effective pixel density on fast-motion clips.

### 3. Viewer Snappiness, Timeline Flicker Markers, & UX Polish
- **Dirty-Rect Brush Compositing:** `ViewerWidget` caches the base RGB array and recomposites only the brush `DirtyRoi` during drags (`0.18 ms` p95, `0` stalls `> 100 ms`).
- **Timeline Flicker Markers (`T-Q02`):** Automatic `> 20%` mask-area jump detection renders clickable amber ticks on `MaskStateStrip` with `Mask -> Next / Previous Flagged Frame` (`Ctrl+Right` / `Ctrl+Left`) and clear status-bar feedback.
- **Model Manager & Export Polish:** Added `"Open Models Folder"` in `ModelManagerDialog` (showing `edgetam`, `matanyone_e`, and `matanyone2`) and `"Reveal in Explorer"` in the status bar after export completes.

### 4. Smaller Portable Bundle & Architecture Cleanup (`v0.2-A` + `v0.2-C`)
- **Trimmed Portable Bundle:** Switched bundled FFmpeg to `gyan.dev` `9.1-essentials` and excluded unused `scipy`, `hf_xet`, `opencv_videoio_ffmpeg`, and unused `PySide6` modules without touching `torch\lib\*.dll`, trimming `dist\VMT` by **`~396 MB`** (`4.75 GB` -> **`4.36 GB`**) and `VMT-0.2.0-win64-portable.zip` to **`2.74 GB`** (`SHA-256 = B291E2ADBBEEF4258797B3493B6315D6BE4CA96F8FB982C2FF4C37C06F52C92D`).
- **Maintainability:** Split `MainWindow` into focused controllers (`Track`, `Matte`, `Export`, `Edit`, `Project`, `shell_builder`, `UiJobStateMachine`), added typed IPC schemas (`src/vmt/core/ipc_schemas.py`), and enabled fast `pytest-xdist` CPU unit runs (`~12 s`).
