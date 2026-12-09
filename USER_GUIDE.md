# VMT User Guide

**Non-commercial use only.** VMT runs 100% offline with zero telemetry or cloud uploads.

## 1. Offline Model Weights Setup
VMT never downloads weights automatically. Open **Help -> Model Weights...** to check status and verify SHA-256 checksums:
- **EdgeTAM:** `edgetam.pt` (SHA-256 prefix `ED2D4850B8792C23...`)
- **MatAnyone 2:** `model.safetensors` (SHA-256 prefix `70D3BF1D85D0AAF2...`) + `config.json` in the same folder

Place them in your configured Models folder (**File -> Settings...** -> **Models Folder**, or click **Locate Models Folder...** in **Help -> Model Weights...**).

## 2. Portable `D:\` Containment
When running the standalone `VMT.exe`, `portable.json` beside `VMT.exe` sets `data_root` (default `D:\Video Masking Project Downloads\vmt_data`) so config, logs, sessions, and temporary files stay strictly on `D:\`. You can also override the data root with the `VMT_DATA_DIR` environment variable.

## 3. Basic Workflow
1. **Open Video (`Ctrl+O`):** Source videos are strictly read-only. Warnings appear in the Inspector for VFR, rotation tags, 10-bit/HDR, or anamorphic clips.
2. **Prompt Subject:** Use **Point (+/−)** (`Left-click` or drag to add, `Right-click` or `Alt+click` to remove) or **Box** on a clear frame.
3. **Track (`T` / `Shift+T`):** Track forward, backward, or across a span. Use `I` / `O` to limit work to an In/Out range.
4. **Correct Frames:** Paint directly with **Brush (`B`)** or **Eraser (`E`)** (`[` / `]` for size, `Shift+[` / `]` for hardness). Edited frames become **locked** (orange on the timeline) and are never overwritten by re-tracking. Undo/Redo with `Ctrl+Z` / `Ctrl+Y`.
5. **Refine Matte (Final Quality):** Click **Refine Matte (Final)** in Tools (`Standard 0.42 MP` default or `High Detail 0.94 MP` for close-ups) to generate soft 0–255 alpha mattes for hair and motion blur.
6. **Export (`Ctrl+E`):** Choose **ProRes 422 HQ gray** (default for DaVinci Resolve), **PNG sequence**, **ProRes 4444 alpha**, **FFV1**, or **Video with matte**.

## 4. Importing Mattes in DaVinci Resolve
1. Import both your original source clip and the exported `*_matte_prores422hq_gray.mov` into the **Media Pool**.
2. Right-click the matte clip in the Media Pool -> **Add as Matte**.
3. On the **Color** page, right-click the node graph -> **Add Matte** -> select the matte clip and connect its alpha output to your node's key input.
4. Data levels are full-range `0–1023` (`Auto` in Resolve Clip Attributes) with matching frame count, frame rate, and timecode.

## 5. Essential Shortcuts
| Shortcut | Action |
|---|---|
| `Ctrl+O` / `Ctrl+E` | Open video / Export matte |
| `Ctrl+S` / `Ctrl+Shift+S` | Save / Save As `.vmt.json` project |
| `Ctrl+,` | Open Settings |
| `Space` | Play / Pause |
| `Left` / `Right` (`Shift` = 10f) | Step frames |
| `I` / `O` | Set In / Out working range |
| `T` / `Shift+T` | Track forward / Track span |
| `B` / `E` | Brush / Eraser (`[` / `]` size, `Shift+[` / `]` hardness) |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `M` / `Z` | Cycle display mode / Zoom fit |
| `Esc` | Cancel active job |
| `?` or `F1` | Keyboard Shortcuts cheat sheet |

## 6. Troubleshooting
- **Copy Diagnostics:** Use **Help -> Copy Diagnostics** to copy a sanitized summary (app/GPU/driver/FFmpeg versions, settings, and recent log tail with user/media paths redacted) to the clipboard.
- **GPU Disabled:** Confirm you have an NVIDIA GPU with `>= 4 GB VRAM` and driver `>= 560.94`.
- **Clean Temp Files:** Use **File -> Settings... -> Clean Temp Sessions Now** to remove any orphan session folders.
