# StridIt 1.2.2 User Guide

## 1. First-Run Setup & Storage Settings
On your first launch, StridIt opens the **Welcome to StridIt** setup dialog so you can choose where to store:
- **App Data & Temp Sessions:** Ephemeral proxy videos, mask caches, logs, AI weights (`<data_root>\models`), and crash-recovery autosaves.
- **Default Export Folder:** Pre-filled destination in the Export dialog.

You can change these folders anytime in **File → Settings…** (live free disk space is shown beside each folder). In Portable mode (`portable.json` beside `StridIt.exe`), all paths stay relative to the portable folder.

## 2. Downloading AI Weights (Offline-First)
StridIt never connects to the internet automatically and sends zero telemetry. Open **Help → Model Weights…** to download and SHA-256-verify `edgetam.pt` and `matanyone_e.pth` (with resumable HTTP Range support from GitHub), or copy weights manually into `<data_root>\models`.

## 3. Navigation, Prompting & Tracking
1. Open a video (`Ctrl+O`) or drag-and-drop it into the viewer. Source videos are strictly **read-only**.
2. **Navigate comfortably:**
   - **Touchpad:** Two-finger scroll pans smoothly; pinch zooms in/out.
   - **Mouse:** Middle-drag or `Alt+Left-drag` (or `H` Pan tool) pans; `Ctrl+Wheel` zooms.
   - **View shortcuts:** `F`/`Z` fits to view, `1` sets 100% zoom, `M` cycles QC modes, hold `\` to peek at the **Original** frame.
3. Use **Point (`P`)** (Left-click = include, Right-click = exclude) or **Box (`R`)** to select your subject on any frame.
4. Click **Track (`T`)** (or `Shift+T` for backward, `Alt+T` for forward) to propagate across the clip or active `I`/`O` range.
5. **Occlusion & Hard Cuts:** EdgeTAM uses automatic black-frame/collapse memory gating to resist dropouts. If a subject drifts, paint a correction and press **`Shift+R` (Lock & Re-Track Span)** to re-track only up to the nearest locked keyframe or cut.
6. **Flicker Review:** Frames with `> 20%` mask-area jumps are flagged on the timeline strip. Use **`Ctrl+Right`** / **`Ctrl+Left`** to jump between flagged frames, and **`Shift+Up`** / **`Shift+Down`** to jump between locked keys.

## 4. Multi-Subject Layers
Use the **LAYERS** panel on the right to:
- **Delete** removes the active layer after a confirmation prompt (also purges its undo history and cached masks).
- Click the color swatch to customize each layer's overlay tint.
- Toggle **Visibility** (`V`) to include/exclude a layer from viewer overlays and multi-layer exports.
- Toggle **Lock** (`Shift+L`) to protect a finished layer from accidental brush strokes, prompts, tracking, or re-matting.

## 5. Manual Brush, Eraser & Undo
- Press **`B`** (Brush) or **`E`** (Eraser); adjust size with **`[`** / **`]`** and hardness with **`Shift+[`** / **`Shift+]`**.
- Press **`Delete`** to clear the current frame's mask, or **`Ctrl+Shift+I`** (**Edit → Invert Frame Mask**) to invert it.
- Manual edits automatically lock that frame so subsequent AI tracking never overwrites your work.
- **`Ctrl+Z`** / **`Ctrl+Y`** (`Ctrl+Shift+Z`) undoes and redoes mask strokes, range clears, and prompts per layer.

## 6. Matte QC, Edge Finishing & Soft Matting
- Switch directly from the Top Canvas Bar between **`Overlay`**, **`Outline`**, **`Alpha`**, **`Checker`**, **`Green`**, **`Magenta`** (ideal for foliage/green-screen spill), and **`Original`**, or **hold `\`** for an instant Original frame peek.
- Adjust **Feather**, **Choke**, **Gamma**, and **De-fringe Preview** in the **Edge Finishing** tab for real-time non-destructive preview; settings are saved in `.stridit.json` and baked at full resolution on export.
- Choose **Fast (720p)** (`0.42 MP`), **Balanced (1080p)** (`0.94 MP`), or **Full Detail (Native)** (`2.07 MP`) and click **Refine Matte** (active layer), **Refine All** (all visible unlocked layers sequentially), or **Preview Matte (24f)**.

## 7. Synchronized Audio Playback & Timeline
- Press **`Space`** / **`K`** to play/pause at 1x forward with synchronized audio.
- Use **`Ctrl+M`** or the **Mute** button and volume slider in the transport bar to control audio (preferences persist across sessions).
- `Ctrl+Wheel` over the timeline zooms horizontally. Stepping (`Left`/`Right`), scrubbing, or shuttle rates (`J`/`L`) mute audio cleanly and resume sync on 1x play.
- Drag panel splitters or collapse Clip Metadata as needed; restore defaults anytime via **View → Reset Workspace Layout**.

## 8. Exporting & DaVinci Resolve Workflow
Press **`Ctrl+E`** (**File → Export…**) to open the **Export** dialog:
- **Output modes:**
  - **Video** *(default)*: Matches source resolution, frame rate, color, and audio at maximum quality (`.mp4`).
  - **Transparent Video**: ProRes 4444 RGBA (16-bit alpha), 8-bit/16-bit PNG sequence, or 32-bit float OpenEXR linear-light RGBA (`ZIP16`).
  - **Matte Only**: ProRes 422 HQ (10-bit full-range grayscale — DaVinci Resolve default), FFV1 lossless, 8-bit/16-bit PNG sequence, or 32-bit float OpenEXR grayscale (`ZIP16`).
- **Advanced Options** (collapsible):
  - **Alpha mode:** *Premultiplied* (recommended for DaVinci Resolve / Fusion) or *Straight* (recommended for After Effects / Premiere).
  - **Mask quality:** *Soft Matte (Final Quality)* for hair/semi-transparency or *Fast Binary (Draft)* for quick checks.
  - **Color cleanup:** Enable **Remove edge color spill (De-fringe)** to remove background halo on semi-transparent edges.
  - **Layers:** Export **Active Layer**, **Combined (Visible)**, or **Separate per Visible Layer** (disk-space preflight scales automatically by layer count).
- **Reveal in Explorer:** After export completes, click the toast action (or right-click in the Render Queue) to open Windows Explorer with the exported file selected.
- **Batch Render Queue:** Save your project (`Ctrl+S` → `.stridit.json`), click **Add to Queue…** in Export, and manage overnight jobs in **File → Render Queue…**.
- **Timeline Markers:** Export Scene Cuts, Flagged Flicker, and Locked Keyframes via **File → Export Markers…** as CMX 3600 EDL or Resolve/FCP XML.

## 9. Keyboard Shortcuts
Press **`?`** or **`F1`** in StridIt anytime to view the full searchable cheat sheet (`Space`/`K`, `J`/`L`, `Left`/`Right`, `Ctrl+M`, `I`/`O`, `F`/`Z`, `1`, `M`, `\`, `P`/`R`/`B`/`E`/`H`, `[`/`]`, `T`/`Shift+T`/`Alt+T`/`Shift+R`, `Ctrl+Shift+N`, `F2`, `V`, `Shift+L`, `Delete`, `Ctrl+Z`/`Ctrl+Y`, `Ctrl+O`/`Ctrl+S`/`Ctrl+E`, `Esc`).

## 10. Troubleshooting FAQ
- **GPU / Driver Warning:** Ensure an NVIDIA GPU with `>= 4 GB` VRAM and driver `>= 560.94` is active. StridIt enforces a `<= 3.2 GB` NVML cap to avoid CUDA out-of-memory crashes.
- **SmartScreen Warning on First Run:** StridIt is unsigned open-source software. Verify the SHA-256 hash against the GitHub Release page, then click **More info → Run anyway**.
- **Out of Disk Space:** Check the free-space readout in **File → Settings…** and use **Clean Temp Sessions Now** to remove abandoned temp caches.
- **Filing a Bug Report:** Use **Help → Copy Diagnostics** to copy sanitized system, GPU, and log details (usernames and media paths are redacted automatically).
- **Quick Start & Folders:** Open **Help → Quick Start Guide…** for the 4-step workflow and VFX glossary, or use **Help → Open Logs Folder** and **Help → Open Data Folder** for one-click access in Windows Explorer.
- **HDR Video Preview:** For 10-bit PQ/HLG HDR clips, StridIt automatically applies Hable BT.709 tone-mapping strictly to the 720p viewer proxy for accurate preview (source files and exports are never altered).
- **Manual Update Check:** Open **Help → Check for Updates…** to check GitHub Releases on demand (StridIt never checks in the background).
- **Legacy Projects:** StridIt `1.2.2` opens legacy `.vmt.json` projects seamlessly and saves in `.stridit.json` v2 format.
