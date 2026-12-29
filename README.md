<p align="center">
  <img src="docs/assets/stridit-logo.svg" alt="StridIt Logo" width="72" height="72" />
</p>

# StridIt

[![CI](https://github.com/Vihaan-Aswal/StridIt/actions/workflows/ci.yml/badge.svg)](https://github.com/Vihaan-Aswal/StridIt/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Free, offline, Windows desktop AI video rotoscoping and soft-alpha matting built for DaVinci Resolve and pro NLE workflows — engineered to run cleanly on 4 GB NVIDIA GPUs.**

![StridIt Demo](docs/assets/stridit-demo.gif)

![StridIt 1.2.2 Workspace](docs/assets/stridit-workspace.png)

---

## Features

- **Multi-Subject Layers:** Track and matte multiple independent subjects in one project with per-layer colors, visibility, lock guards, cross-layer Undo/Redo, and `Active` / `Combined` / `Separate per Layer` exports.
- **Draft Tracking + Final Soft Matting:** Powered by **EdgeTAM** (tracking with occlusion memory gating and 300-frame overlap handoff) and **MatAnyone-E** (crop-localized FP32 soft alpha matting with `Fast 720p`, `Balanced 1080p`, and `Full Detail / Native` tiers).
- **Live Edge Finishing & Matte QC:** Non-destructive `Feather`, `Choke`, `Gamma`, and 2-pass blur-fusion Foreground Color Decontamination (`De-fringe`), plus 7 QC backdrops (`Overlay`, `Outline`, `Alpha`, `Checker`, `Green`, `Magenta`, `Original`) and hold-`\` original peek.
- **Smooth Navigation & Studio UI:** Two-finger touchpad panning and pinch-to-zoom, discrete mouse `Ctrl+Wheel` zoom, responsive 2-row zoomable timeline (`~338×` faster painting on 10k-frame clips), dark Swiss Cutout "S" installer, and `Reveal in Explorer` after export.
- **Redesigned Export & Pro NLE Formats:**
  - **Video** (default — matches source resolution, frame rate, color, and audio at maximum quality)
  - **Transparent Video** (`ProRes 4444 RGBA`, 16-bit alpha, Straight or Premultiplied; 8-bit/16-bit PNG sequence; 32-bit float OpenEXR `ZIP16`)
  - **Matte Only** (`ProRes 422 HQ` 10-bit full-range grayscale — DaVinci Resolve default; `FFV1` lossless; PNG/EXR matte sequences)
- **Batch Render Queue:** Queue multiple `.stridit.json` (or legacy `.vmt.json`) projects for unattended overnight matting and export with crash-safe JSON persistence.
- **Synchronized Audio Playback & Timeline Markers:** Bounded-RAM PyAV audio playback with `QAudioSink` A/V sync (`Ctrl+M` mute, volume slider) and CMX 3600 EDL / DaVinci Resolve XML marker export.
- **v1.2.2 Tier A Upgrades:** Synced `MatAnyone-E` (`25b0562f`) with Conv+BN encoder fusion (`fuse_encoders`), added ProRes 4444 NCLC/vendor tags (`-vendor apl0`, `-movflags +write_colr`), audio passthrough AAC fallback, HDR PQ/HLG 720p viewer proxy tone-mapping, one-click **Invert Frame Mask** (`Ctrl+Shift+I`), destructive layer-delete confirmation, and strictly manual **Help → Check for Updates…** (zero background polling).
- **v1.2.1 Safety, Hotfix & Studio UX:** Fixed Refine Matte missing transitive dependencies (`imageio`, `requests`, `iopath`) and installer sidebar font rendering, hardened per-user uninstall cleanup + Win32 Job Objects + non-ASCII path handling, added **Help → Quick Start Guide**, **Open Logs/Data Folder**, plain-English tooltips, friendly errors, and dialog Tab accessibility.
- **v1.2.0 Performance Core:** Pooled zero-copy shared-memory transfers (up to **7.6×** faster 1080p / **6.1×** faster 4K), `MaskStore v3` RLE indexing and split LRU caches (**2.0×** faster writes), **9–15×** faster `paste_alpha_to_full_frame`, concurrent worker shutdown (**2.1×** faster), and stat-cached model verification (**134×** faster repeats).
- **100% Offline Inference & Zero Telemetry:** Only user-initiated one-time AI weight downloads connect to GitHub (HTTPS + SHA-256 verified). Read-only source video guarantee, with **App Data** and **Default Export** folders configurable in First-Run Setup and `File -> Settings` (AI weights always live inside `<data_root>\models`).

![StridIt 1.2.0 Matte QC Backdrop and Edge Finishing](docs/assets/stridit-matte-qc.png)

---

## System Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **GPU:** NVIDIA GPU with CUDA 12.6 support, driver **`>= 560.94`**, **`>= 4 GB` VRAM** (tested on GTX 1650 Ti 4 GB with strict `<= 3.2 GB` NVML cap)
- **RAM:** 16 GB recommended (8 GB minimum)
- **Disk:** ~5 GB for application + AI weights (`edgetam.pt` & `matanyone_e.pth`), plus workspace headroom for exports

---

## Installation

### Option 1: Windows Per-User Installer (Recommended)
1. Download `StridIt-1.2.2-win64-Setup.exe` (`1.61 GiB`, `1,725,580,761 B`) and `SHA256SUMS.txt` from the [Releases](https://github.com/Vihaan-Aswal/StridIt/releases) page.
2. Verify the SHA-256 checksum (`FBF08B67F7257BD6400C441938A121464FFD85B79F746331DD1F5AA15D61D0C6`):
   ```powershell
   Get-FileHash .\StridIt-1.2.2-win64-Setup.exe -Algorithm SHA256
   ```
3. Run the installer (no administrator privileges required; installs under `%LOCALAPPDATA%\Programs\StridIt` by default and keeps App Data inside `<install_dir>\data`).
4. On first launch, confirm your **App Data** and **Default Export** folders and download the AI weights via **Help → Model Weights…** (weights are stored automatically in `<data_root>\models`).

### Option 2: Portable Mode (Self-Contained, Zero `C:\` Writes)
- Because `StridIt-1.2.2-win64-portable.zip` (`2.75 GiB`, `2,949,185,371 B`, SHA-256 `E48533E7D27F5A7D4FFB9E367C5EB0049D7756BA814991DE214B469FCD8DD1D8`) exceeds GitHub Releases' `2.0 GiB` per-asset cap, it is not attached directly to the GitHub Release.
- You can either install `StridIt-1.2.2-win64-Setup.exe` onto any folder/drive (no admin privileges required) or build a portable ZIP locally from source via `packaging\build_release.ps1 -CreateZip` (placing `portable.json` beside `StridIt.exe` keeps all sessions, logs, and settings inside the extracted folder).

> **Windows SmartScreen Note:** Because StridIt is a free, non-commercial open-source release without a commercial EV code-signing certificate, Windows SmartScreen may show *"Windows protected your PC"* on first run. Verify the SHA-256 checksum above, then click **More info → Run anyway**.

---

## Quick Start

1. Open a video (`Ctrl+O`) or drag-and-drop it onto the window.
2. Left-click on your subject to add a foreground prompt (right-click to exclude background), or press `R` for a bounding box.
3. Press `T` to track across the clip (add additional subjects in the **Layers** panel if needed).
4. Refine edges with `B` (Brush) / `E` (Eraser), adjust **Edge Finishing** in the Inspector, and click **Refine Matte** or **Refine All**.
5. Press `Ctrl+E` to export or add the project to the **Render Queue**.

See **[USER_GUIDE.md](USER_GUIDE.md)** for the full walkthrough, keyboard shortcuts, NLE export guide, and troubleshooting.

![StridIt 1.2.0 Export Dialog](docs/assets/stridit-export.png)

---

## Building From Source

```powershell
# 1. Create virtual environment (Python 3.12+, tested on 3.12 & 3.15)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch FIRST (CUDA 12.6 for GPU, or /whl/cpu for CPU-only)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. Install StridIt, dev tools, and timm
pip install -e ".[dev]" timm

# 4. Run StridIt
python -m stridit
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for pinned `EdgeTAM` / `MatAnyone-E` setup, testing (`pytest`, `ruff`, `mypy --strict`), and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the process/SHM architecture.

---

## Licensing

- **StridIt original source code:** [MIT License](LICENSE) (Copyright 2026 Vihaan Aswal).
- **MatAnyone-E (AI matting engine):** **S-Lab License 1.0** (Copyright 2023 S-Lab) — **non-commercial use only**. Commercial use requires separate permission from S-Lab / NTU.
- **EdgeTAM (AI tracker):** **Apache License 2.0**.
- **FFmpeg / FFprobe (bundled standalone executables):** **GPL-3.0** — invoked strictly out-of-process via subprocess (never linked into StridIt's Python process). Source available at [ffmpeg.org](https://ffmpeg.org/) and [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/).
- Full third-party notices are included in `THIRD_PARTY_LICENSES.txt` and `Help → About StridIt & Licenses…`.
