# StridIt 1.0.0 User Guide

## 1. First-Run Setup & Storage Settings
On your first launch, StridIt opens the **Welcome to StridIt** setup dialog so you can choose where to store:
- **App Data & Temp Sessions:** Ephemeral proxy videos, mask caches, logs, and crash-recovery autosaves.
- **AI Models Folder:** `edgetam.pt` and `matanyone_e.pth` weights.
- **Default Export Folder:** Pre-filled destination in the Export dialog.

You can change these folders anytime in **File → Settings...** (live free disk space is shown beside each folder). In Portable mode (`portable.json` beside `StridIt.exe`), all paths stay relative to the portable folder.

## 2. Downloading AI Weights (Offline-First)
StridIt never connects to the internet automatically. Open **Help → Model Weights...** to download and SHA-256-verify `edgetam.pt` and `matanyone_e.pth` (with resumable HTTP Range support), or point **AI Models Folder** to an existing offline copy.

## 3. Prompting & Tracking
1. Open a video (`Ctrl+O`) or drag-and-drop it into the viewer. Source videos are strictly **read-only**.
2. Use **Point (+/-)** (Left-click = include, Right-click = exclude) or **Box (`R`)** to select your subject on any frame.
3. Click **Track (`T`)** (or `Shift+T` for backward) to propagate across the clip or active `I`/`O` range.
4. **Occlusion & Hard Cuts:** EdgeTAM uses automatic black-frame/collapse memory gating to resist dropouts. If a subject drifts, paint a correction and press **`Shift+R` (Lock & Re-Track Span)** to re-track only up to the nearest locked keyframe or cut.
5. **Flicker Review:** Frames with `> 20%` mask-area jumps are flagged on the timeline strip. Use **`Ctrl+Right`** / **`Ctrl+Left`** to jump between flagged frames.

## 4. Multi-Subject Layers
Use the **LAYERS** panel on the left to:
- Click **`+`** to add a new subject layer, **Rename** to label it, or **Delete** to remove it (also purges its undo history and cached masks).
- Click the color swatch to customize each layer's overlay tint.
- Toggle **Vis** (visibility) to include/exclude a layer from viewer overlays and multi-layer exports.
- Toggle **Lock** to protect a finished layer from accidental brush strokes, prompts, tracking, or re-matting.

## 5. Manual Brush, Eraser & Undo
- Press **`B`** (Brush) or **`E`** (Eraser); adjust size with **`[`** / **`]`** and hardness with **`Shift+[`** / **`Shift+]`**.
- Manual edits automatically lock that frame so subsequent AI tracking never overwrites your work.
- **`Ctrl+Z`** / **`Ctrl+Y`** (`Ctrl+Shift+Z`) undoes and redoes mask strokes, range clears, and prompts per layer.

## 6. Live Edge Finishing & Soft Matting
- Adjust **Feather**, **Choke**, **Matte Gamma**, and **De-fringe Preview** in the right-hand **INSPECTOR** panel for real-time non-destructive preview; settings are saved in `.stridit.json` and baked at full resolution on export.
- Choose **Standard (0.42 MP)**, **High Detail (0.94 MP)**, or **Ultra / Native (2.07 MP)** and click **Refine Matte (Final)** (active layer) or **Refine All Layers** (all visible unlocked layers sequentially).

## 7. Synchronized Audio Playback
- Press **`Space`** / **`K`** to play/pause at 1x forward with synchronized audio.
- Use **`Ctrl+M`** or the **Mute** button and volume slider in the transport bar to control audio (preferences persist across sessions).
- Stepping (`Left`/`Right`), scrubbing, or shuttle rates (`J`/`L`) mute audio cleanly and resume sync on 1x play.

## 8. Exporting & DaVinci Resolve Workflow
Press **`Ctrl+E`** (**File → Export...**):
- **Presets:** ProRes 422 HQ (Grayscale, Resolve default), ProRes 4444 RGBA (16-bit alpha), 16-bit PNG sequence, 8-bit PNG sequence, 32-bit float OpenEXR matte (`grayf32le`) or linear-light RGBA (`gbrapf32le`, `ZIP16`), FFV1 lossless, and H.264 Composite.
- **Alpha Mode:** Premultiplied (default for ProRes 4444 & OpenEXR RGBA) or Straight (default for PNG). Enable **Foreground Color Decontamination (De-fringe)** to remove background spill on semi-transparent edges.
- **Layers Scope:** Export **Active Layer**, **Combined (Visible)**, or **Separate per Visible Layer** (disk-space preflight automatically scales by layer count).
- **Batch Render Queue:** Save your project (`Ctrl+S` → `.stridit.json`), click **Add to Queue...** in Export, and manage overnight jobs in **File → Render Queue...**.
- **Timeline Markers:** Export Scene Cuts, Flagged Flicker, and Locked Keyframes via **File → Export Markers...** as CMX 3600 EDL or Resolve/FCP XML.

## 9. Keyboard Shortcuts
Press **`?`** or **`F1`** in StridIt anytime to view the full cheat sheet (`Space`/`K`, `J`/`L`, `Left`/`Right`, `Ctrl+M`, `I`/`O`, `Z`, `1`, `M`, `B`/`E`/`R`, `[`/`]`, `T`/`Shift+T`/`Shift+R`, `Ctrl+Z`/`Ctrl+Y`, `Ctrl+O`/`Ctrl+S`/`Ctrl+E`, `Esc`).

## 10. Troubleshooting
- **GPU / Driver Warning:** Ensure an NVIDIA GPU with `>= 4 GB` VRAM and driver `>= 560.94` is active.
- **Diagnostics:** Use **Help → Copy Diagnostics** to copy sanitized system/GPU/log details when filing a bug report.
- **Legacy Projects:** StridIt `1.0.0` opens legacy `.vmt.json` projects seamlessly and saves in `.stridit.json` v2 format.

---

## v1.1 Workspace & Shortcut Additions

- **Tool Rail & Contextual Options Bar:** `P` (Point), `R` (Box), `B` (Brush), `E` (Eraser), `H` (Pan — plus Middle-drag or `Alt+Left-drag` pan anytime).
- **Matte QC Backdrops & Peek:** Switch directly from the Top Canvas Bar between `Overlay`, `Outline`, `Alpha`, `Checker`, `Green`, **`Magenta`** (ideal for foliage/green-screen spill), and `Orig`, or **hold `\`** for an instant Original frame peek.
- **2-Row Zoomable Timeline:** `Ctrl+Wheel` zooms the unified timeline track horizontally; use the directional Flagged Flicker (`Ctrl+Left`/`Ctrl+Right`) and Locked Key (`Shift+Down`/`Shift+Up`) buttons to jump between review points.
- **Layer & Mask Shortcuts:** `Ctrl+Shift+N` (Add Subject Layer), `F2` (Rename Active Layer), `V` (Toggle Visibility), `Shift+L` (Toggle Lock), `Delete` (Clear Frame Mask).
- **Workspace Layout:** Drag panel splitters or collapse Clip Metadata as needed; restore defaults anytime via **View → Reset Workspace Layout**.
