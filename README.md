<p align="center">
  <img src="docs/assets/stridit-logo.svg" alt="StridIt Logo" width="72" height="72" />
</p>

# StridIt

[![CI](https://github.com/Vihaan-Aswal/Masking-Tool/actions/workflows/ci.yml/badge.svg)](https://github.com/Vihaan-Aswal/Masking-Tool/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Free, offline, Windows desktop AI video rotoscoping and soft-alpha matting built for DaVinci Resolve and pro NLE workflows — engineered to run cleanly on 4 GB NVIDIA GPUs.**

![StridIt 1.1.0 Workspace](docs/assets/stridit-workspace.png)

---

## Features

- **Multi-Subject Layers:** Track and matte multiple independent subjects in one project with per-layer colors, visibility, lock guards, cross-layer Undo/Redo, and `Active` / `Combined` / `Separate per Layer` exports.
- **Draft Tracking + Final Soft Matting:** Powered by **EdgeTAM** (tracking with occlusion memory gating and 300-frame overlap handoff) and **MatAnyone-E** (crop-localized FP32 soft alpha matting with `Standard 0.42 MP`, `High Detail 0.94 MP`, and `Ultra 2.07 MP` tiers).
- **Live Edge Finishing & De-fringing:** Non-destructive `Feather`, `Choke`, `Matte Gamma`, and 2-pass blur-fusion Foreground Color Decontamination with live viewer preview and full-resolution export baking.
- **Pro NLE Exports:**
  - **ProRes 422 HQ** (10-bit full-range grayscale external matte — DaVinci Resolve default)
  - **ProRes 4444 RGBA** (`-alpha_bits 16`, Straight or Premultiplied)
  - **16-bit PNG Sequence** (`gray16be`) & **8-bit PNG Sequence**
  - **32-bit Float OpenEXR Sequence** (`ZIP16`, grayscale `grayf32le` or linear-light `gbrapf32le` RGBA)
  - **FFV1 Lossless** & **H.264 Composite Preview** (with source audio stream-copied)
- **Batch Render Queue:** Queue multiple `.stridit.json` (or legacy `.vmt.json`) projects for unattended overnight matting and export with crash-safe JSON persistence.
- **Synchronized Audio Playback & Timeline Markers:** Bounded-RAM PyAV audio playback with `QAudioSink` A/V sync (`Ctrl+M` mute, volume slider) and CMX 3600 EDL / DaVinci Resolve XML marker export.
- **100% Offline & User-Controlled Storage:** Zero telemetry, read-only source video guarantee, and 3-tier storage controls (App Data, AI Models, and Default Export folders configurable in First-Run Setup and `File -> Settings`).

---

## System Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **GPU:** NVIDIA GPU with CUDA 12.6 support, driver **`>= 560.94`**, **`>= 4 GB` VRAM** (tested on GTX 1650 Ti 4 GB with strict `<= 3.2 GB` NVML cap)
- **RAM:** 16 GB recommended (8 GB minimum)
- **Disk:** ~5 GB for application + AI weights (`edgetam.pt` & `matanyone_e.pth`), plus workspace headroom for exports

---

## Installation

### Option 1: Windows Per-User Installer (Recommended)
1. Download `StridIt-1.1.1-win64-Setup.exe` (`1.61 GiB`, `1,725,611,596 B`) and `SHA256SUMS.txt` from the [Releases](https://github.com/Vihaan-Aswal/Masking-Tool/releases) page.
2. Verify the SHA-256 checksum (`1EFD5D39F4AFD61F94AAB4C5EF294F795B11EB90B192DA4E27253560267424D6`):
   ```powershell
   Get-FileHash .\StridIt-1.1.1-win64-Setup.exe -Algorithm SHA256
   ```
3. Run the installer (no administrator privileges required; installs under `%LOCALAPPDATA%\Programs\StridIt` by default and dynamically keeps App Data inside `<install_dir>\data`).
4. On first launch, confirm your **App Data** and **Default Export** folders and download the AI weights via **AI Models...** (weights are stored automatically in `<data_root>\models`).

### Option 2: Portable Mode (Self-Contained, Zero `C:\` Writes)
- Because `StridIt-1.1.1-win64-portable.zip` (`2.74 GiB`, `2,946,894,512 B`, SHA-256 `8BEEC71CA27ED403D3EE75B398731D37036CCF390B9B657302F9888232F5B1FF`) exceeds GitHub Releases' `2.0 GiB` per-asset cap, it is not attached directly to the GitHub Release.
- You can either install `StridIt-1.1.1-win64-Setup.exe` onto any folder/drive (no admin privileges required) or build a portable ZIP locally from source via `scripts\build_release.ps1 -CreateZip` (placing `portable.json` beside `StridIt.exe` keeps all sessions, logs, and settings inside the extracted folder).

> **Windows SmartScreen Note:** Because StridIt is a free, non-commercial open-source release without a commercial EV code-signing certificate, Windows SmartScreen may show *"Windows protected your PC"* on first run. Verify the SHA-256 checksum above, then click **More info -> Run anyway**.

---

## Quick Start

1. Open a video (`Ctrl+O`) or drag-and-drop it onto the window.
2. Left-click on your subject to add a foreground prompt (right-click to exclude background), or press `R` for a bounding box.
3. Press `T` to track across the clip (add additional subjects in the **Layers** panel if needed).
4. Refine edges with `B` (Brush) / `E` (Eraser), adjust **Edge Finishing** in the Inspector, and click **Refine Matte (Final)** or **Refine All Layers**.
5. Press `Ctrl+E` to export or add the project to the **Render Queue**.

See **[USER_GUIDE.md](USER_GUIDE.md)** for the full walkthrough, keyboard shortcuts, and troubleshooting.

![StridIt Export Dialog](docs/assets/stridit-export.png)

---

## Building From Source

```powershell
# 1. Create virtual environment (Python 3.11+, tested on 3.15)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install StridIt and dependencies
pip install -e .
pip install PySide6 numpy opencv-python-headless av psutil nvidia-ml-py timm hydra-core
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 3. Run StridIt
python -m stridit
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for testing (`pytest`, `ruff`, `mypy --strict`) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the process/SHM architecture.

---

## Licensing

- **StridIt original source code:** [MIT License](LICENSE) (Copyright 2026 Vihaan Aswal).
- **MatAnyone-E (AI matting engine):** **S-Lab License 1.0** (Copyright 2023 S-Lab) — **non-commercial use only**. Commercial use requires separate permission from S-Lab / NTU.
- **EdgeTAM (AI tracker):** **Apache License 2.0**.
- **FFmpeg / FFprobe (bundled standalone executables):** **GPL-3.0** — invoked strictly out-of-process via subprocess (never linked into StridIt's Python process). Source available at [ffmpeg.org](https://ffmpeg.org/) and [gyan.dev/ffmpeg/builds](https://www.gyan.dev/ffmpeg/builds/).
- Full third-party notices are included in `THIRD_PARTY_LICENSES.txt` and `Help -> About StridIt & Licenses...`.
