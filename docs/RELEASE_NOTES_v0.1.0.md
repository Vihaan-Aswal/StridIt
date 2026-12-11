# VMT v0.1.0 Release Notes & Known Limits (`M6B-07`, `M6B-06`, `R-29`)

**Non-commercial use only.** VMT runs 100% offline with zero telemetry, accounts, or automatic network calls.

## 1. Highlights
- **Interactive AI Tracking (`EdgeTAM`):** Point (`+`/`-`, click or disappearing stroke) and Box prompting with fast 720p proxy scrubbing, live mask overlays (6 display modes), scene-cut detection, and `<= 300`-frame segmented tracking.
- **Final Quality Soft-Alpha Matting (`MatAnyone 2`):** Crop-budgeted FP32 matting (`Standard 0.42 MP` default / `High Detail 0.94 MP`) with 4-frame overlap soft-alpha crossfading across chunks, strict `3.2 GB` VRAM guard (`D-07` single GPU worker at a time), and seam-free full-resolution paste-back (tested up to 4K).
- **Correction Tools & Projects:** Continuous Brush/Eraser with radial feathering, 100-step ROI Undo/Redo, locked keyframes, span-limited re-tracking, AI gap fill, `.vmt.json` project save/relink, and 60 s crash-safe autosave.
- **DaVinci Resolve Export:** ProRes 422 HQ gray (default, 0–1023 full range), PNG sequence, ProRes 4444 alpha, FFV1, and Video-with-matte (NVENC/x264 with audio copy), preserving frame count, frame rate (CFR/VFR), and timecode.
- **Standalone Offline Packaging:** PyInstaller `onedir` bundle with bundled `ffmpeg.exe`/`ffprobe.exe`, `models.json` manifest with opt-in **Download / Resume** (HTTP `Range` + SHA-256 verification), `portable.json` `D:\` containment, `File -> Settings...`, `Help -> Model Weights...`, `Help -> Copy Diagnostics`, and `Help -> About VMT & Licenses...`.
- **Hardening & Quality Verification (M7):** 10-clip regression suite with stored baselines (`IoU = 0.9989–1.0000`), 1-click **Preview Matte (24f)** (`FR-F05`), Inspector `start_time` offset warning, battery-power & thermal-slowdown indicators, and `M6A-09` FFmpeg/FFprobe argument hardening.

## 2. System Requirements & Tested Configuration (`R-29`)
- **OS:** Windows 10 / 11 (64-bit)
- **GPU:** NVIDIA GPU with `>= 4 GB VRAM` and driver `>= 560.94` (CUDA 12.6)
- **RAM:** 16 GB recommended
- **Tested Configuration:** Verified on one reference PC (Intel i5-10300H, 16 GB RAM, NVIDIA GTX 1650 Ti 4 GB, Windows 11, driver 610.91). No support promise is made beyond this configuration; hardware/driver status is displayed in-app.

## 3. Distribution & Windows Security (`P-11`, `M6B-06`)
- **Primary Delivery:** Zero-admin portable `onedir` folder (`4865.7 MB / 4.75 GB` extracted; `VMT-0.1.0-win64-portable.zip` `2984.6 MB / 2.91 GB`, `SHA-256: 5AFADD666DFB11BD471FC9FDD47E5DB55B58F94F6A9FF8D864BB685A77CA285B`) with `portable.json` keeping all runtime data on `D:\` (zero `C:\` writes). An optional per-user Inno Setup template is provided at `packaging/vmt_installer.iss`.
- **Unsigned Executable:** v0.1.0 is not code-signed. Windows SmartScreen may show *"Windows protected your PC"* on first run — choose **More info -> Run anyway**. Adding a Windows Defender folder exclusion for the extracted `VMT\` folder avoids DLL scan delays on startup.

## 4. Licensing & Compliance (`D-01`, `P-08`, `T-I04`)
- **MatAnyone 2:** S-Lab License 1.0 (**non-commercial use only**).
- **EdgeTAM / SAM 2:** Apache-2.0.
- **FFmpeg / FFprobe (`P-08`):** Bundled as separate standalone GPL-3.0 executables (`_internal/bin/ffmpeg.exe`, `ffprobe.exe`, `gyan.dev` build), never linked into VMT's Python process.
- Complete notices and license texts ship in `THIRD_PARTY_LICENSES.txt` and **Help -> About VMT & Licenses...**.

## 5. Known Limits (`docs/06` §10)
- Single-subject masking only (multi-subject layers deferred to v2).
- MatAnyone 2 is optimized for human subjects; non-human or transparent props may require Draft quality or manual Brush touch-ups.
- Automatic re-entry after long full occlusions is deferred to v2 (use mid-clip correction + span re-tracking).
- 8-bit alpha output only (no 16-bit alpha or EXR sequences in v1).
- No audio playback, no auto-update, no cloud features, and no macOS/AMD/Intel-GPU support in v1.
