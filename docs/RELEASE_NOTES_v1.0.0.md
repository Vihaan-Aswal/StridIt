# StridIt v1.0.0 Release Notes

**Release Date:** 2026-12-14  
**Target Platform:** Windows 10/11 64-bit, NVIDIA GPU (CUDA 12.6, driver `>= 560.94`, `>= 4 GB` VRAM)

---

## What's New in StridIt 1.0.0

### Official Brand & Desktop Experience
- **Rebranded to StridIt (`1.0.0`):** Unified branding across `StridIt.exe`, `.stridit.json` project files (with full read compatibility for legacy `.vmt.json` projects and autosaves), Windows taskbar `AppUserModelID` (`StridIt.Desktop.App`), CLI file-open support (`StridIt.exe "<video_or_project>"`), and a friendly interactive crash dialog with **Copy Diagnostics** and **Open Logs Folder**.
- **3-Tier User-Controlled Storage:** Deterministic resolution across environment overrides (`STRIDIT_DATA_DIR` / `VMT_DATA_DIR`), Portable mode (`portable.json` beside `StridIt.exe`), and Installed mode (`HKCU\Software\StridIt` per-user registry). Users can configure **App Data & Sessions**, **AI Models**, and **Default Export** folders in **File → Settings...** or on first launch via the **Welcome to StridIt** setup dialog.
- **MIT License & Verified Notices:** StridIt's original source code is licensed under the **MIT License** (`LICENSE`). Third-party notices document verified upstream licenses: **MatAnyone-E** (S-Lab License 1.0, non-commercial use only), **EdgeTAM** (Apache-2.0), and standalone bundled **FFmpeg / FFprobe** (GPL-3.0).

### Complete Feature Set
- **Multi-Subject Layers:** Independent per-subject masks, soft mattes, colors, visibility, locks, cross-layer Undo/Redo, multi-`obj_id` EdgeTAM tracking + 300-frame overlap handoff, sequential `Refine All Layers`, and `Active` / `Combined` / `Separate` export & Batch Render Queue routing.
- **Pro Compositing & Exports:** Live `Feather`/`Choke`/`Matte Gamma` + Foreground Color Decontamination (De-fringe), ProRes 422 HQ, 16-bit ProRes 4444 RGBA (Straight/Premultiplied), 16-bit PNG, and 32-bit float ZIP16 OpenEXR (`grayf32le` / linear `gbrapf32le`).
- **Synchronized Audio & Timeline Markers:** Bounded-RAM PyAV audio playback synced to `QAudioSink` (`Ctrl+M` mute, volume slider) and CMX 3600 EDL / DaVinci Resolve XML marker export.
- **Runtime Pipeline Optimizations:** Zero-disk shared-memory segment loading for EdgeTAM, overlapped CPU crop decode & async PNG persistence during GPU matting, pipelined `export.frame` IPC, stat-validated `MaskStore` LRU chunk caching + batched tracking writes, and vectorized mask hygiene / EXR sRGB LUTs.

---

## Release Artifacts & Checksums
- **Windows Per-User Installer:** `StridIt-1.0.0-win64-setup.exe` — `TBD — populated during release packaging`
- **Portable ZIP:** `StridIt-1.0.0-win64-portable.zip` — `TBD — populated during release packaging`
- **SHA-256 Checksums:** `TBD — populated during release packaging`
