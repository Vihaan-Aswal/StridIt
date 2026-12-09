# VMT — Offline AI Video Masking Tool

**Non-commercial use only** (MatAnyone 2 weights & code are governed by S-Lab License 1.0).

VMT is a free, offline Windows desktop application for single-subject AI video masking (rotoscoping) targeting **DaVinci Resolve**. It pairs **EdgeTAM** (fast interactive tracking) with **MatAnyone 2** (soft-alpha hair/edge refinement) in isolated worker processes that stay within a strict `3.2 GB` VRAM cap on 4 GB NVIDIA GPUs.

## System Requirements
- **OS:** Windows 10 / 11 (64-bit)
- **GPU:** NVIDIA GPU with `>= 4 GB VRAM` (tested on GTX 1650 Ti 4 GB, compute 7.5)
- **NVIDIA Driver:** `>= 560.94` (CUDA 12.6)
- **RAM:** 16 GB recommended
- **Storage:** ~5 GB for the standalone `onedir` bundle + ~300 MB for model weights + export space

## Quick Start (Standalone Portable Bundle)
1. Build or obtain the `onedir` bundle at `D:\Video Masking Project Downloads\build\dist\VMT\`.
2. Double-click `VMT.exe` (reads `portable.json` beside `VMT.exe` so all config, logs, sessions, and temp files stay on `D:\` with zero writes to `C:\`).
3. Verify offline model weights via **Help -> Model Weights...** (`edgetam.pt` and MatAnyone 2 `model.safetensors` + `config.json`).
4. Open a video (`Ctrl+O`), click the subject (`Left-click` add / `Right-click` remove), press `T` to track, optionally run **Refine Matte (Final)**, and export (`Ctrl+E`) as **ProRes 422 HQ gray** for DaVinci Resolve.

See [USER_GUIDE.md](USER_GUIDE.md) for detailed instructions, DaVinci Resolve import steps, shortcuts, and troubleshooting.

## Licensing & Compliance
- **MatAnyone 2:** S-Lab License 1.0 (**non-commercial use only**).
- **EdgeTAM / SAM 2:** Apache-2.0.
- **FFmpeg / FFprobe (`P-08`):** Executed as separate standalone binaries (`_internal/bin/ffmpeg.exe`, `ffprobe.exe`, GPL-3.0 `gyan.dev` build) and never linked into VMT's Python process.
- Full third-party notices ship in `THIRD_PARTY_LICENSES.txt` and are viewable in **Help -> About VMT & Licenses...**.
