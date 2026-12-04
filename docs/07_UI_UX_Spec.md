# 07. UI and UX Specification

Design status: UI layout and wording are **JUDGMENT** (E-J05); this is the one area where JUDGMENT alone is enough to change a decision (`00` section 5). Performance rules in section 8 are requirements with tests.

## 1. Layout (single main window)

```
┌────────────────────────────────────────────────────────────────────────────┐
│ File  Edit  View  Help                                       GPU: ● ready  │
├───────────────┬────────────────────────────────────────────┬───────────────┤
│ TOOLS         │                                            │ INSPECTOR     │
│  Point (+/−)  │            VIEWER (proxy frame             │  Source info  │
│  Box          │             + mask overlay)                │  Warnings     │
│  Brush        │                                            │  Quality:     │
│  Eraser       │                                            │   Draft/Final │
│  Feather ──   │                                            │  Detail:      │
│  Size ────    │                                            │   Standard/High│
│               │                                            │  Edge filter  │
├───────────────┴────────────────────────────────────────────┴───────────────┤
│ ◀ ▶ │ timeline slider with mask-state strip │ frame 0123 / 1800 │ 00:04:03 │
│ mask-state strip: grey = no mask, blue = AI, orange = locked (edited)      │
├────────────────────────────────────────────────────────────────────────────┤
│ JOBS: Tracking 64% ▮▮▮▮▮▯▯  ETA 0:41  [Cancel]       Disk: workspace 38 MB │
└────────────────────────────────────────────────────────────────────────────┘
```

## 2. Main workflow

| Step | User action | App response | Requirement |
|---|---|---|---|
| 1 | Ctrl+O, choose a video | Shows first frame, Source info, warnings (VFR, rotation, HDR, no colour tags) | FR-M01, FR-M03 |
| 2 | Scrub to a clear frame | Smooth scrubbing | FR-M02 |
| 3 | Click the subject (left = add, right or Alt = remove) or draw a box | Mask in under 0.5 s | FR-T01 |
| 4 | Press T (forward), Shift+T (backward) or "Track all" | Masks appear as frames finish; progress and ETA; Cancel available | FR-T02, FR-T03 |
| 5 | Review; scrub; fix bad frames with more clicks or the brush | Correction touches only the span; edited frames become locked (orange) | FR-C01 to FR-C04 |
| 6 | Choose Draft or Final, then File > Export matte | Dialog (section 5) | FR-E01 to FR-E05 |
| 7 | Wait (Final) | Background job; the app stays usable for review | FR-F02 |
| 8 | Close the video | Session folder deleted | FR-S01 |

## 3. Viewer

| Item | Rule |
|---|---|
| Display modes (key M cycles) | Tinted fill (default, 45% red), outline, matte (grayscale), over green |
| Overlay toggle | O |
| Zoom | 25% to 800%, mouse wheel; Z = fit; pan with middle mouse or Space+drag |
| Source of pixels | Proxy frame (at most 720p). The viewer never decodes video. Above 100% zoom of the source resolution it requests the full-resolution frame from the media worker (`media.full_frame`) and keeps the last 3 |
| Frame label | Index and timecode of the **source** frame |

## 4. Tools and shortcuts (defaults)

| Key | Action |
|---|---|
| Space | Play / pause preview |
| Left / Right | Step one frame; Shift = 10 frames |
| Home / End | First / last frame |
| Left click / Right click (or Alt+click) | Positive / negative point |
| B / E | Brush / eraser; `[` and `]` change size; Shift+`[` / `]` change hardness |
| T / Shift+T | Track forward / backward from the current frame |
| Esc | Cancel the active job |
| Ctrl+Z / Ctrl+Y | Undo / redo (at least 50 steps) |
| Ctrl+O / Ctrl+E | Open / export |
| I / O | Set the In / Out point of the working range (FR-M06) |
| P | Preview Final quality on the next 24 frames (FR-F05) |
| M / O / Z | Cycle display mode / toggle overlay / fit zoom |

## 5. Export dialog

| Field | Behaviour |
|---|---|
| Output type | Matte only (default), Video with matte (composite over colour), Video with alpha (ProRes 4444) |
| Preset | Default **ProRes 422 HQ gray**; others as in `05` section 3, each with one line of explanation and a size estimate for this video |
| Quality | Draft or Final; Final shows the estimated time (frames x measured seconds per frame) |
| Destination | Folder and name; never the source folder by default |
| Range | Whole clip or the In/Out range (FR-M06) |
| Name | Default `<source>_matte_<preset>`; asks before replacing anything (FR-E07) |
| Space check | Shows free space; blocks Export if the estimate exceeds free space minus 1 GB; warns above 80% (FR-E04) |
| After export | "Open folder" button; no automatic actions |

## 6. Settings and info

| Panel | Content |
|---|---|
| Hardware | GPU name, VRAM, driver, status "supported / not supported" (FR-Y02) |
| Processing | Detail: Standard (0.42 MP) / High (0.94 MP, shown only if the VRAM guard allows); Edge filter on/off (default off) |
| Storage | Workspace size, models size, logs size, "Clean now"; "Keep session for resume" toggle; model download/delete |
| About | Version, third-party licences with full texts, the sentence "Non-commercial use only" (FR-Y03); "Copy diagnostics" button (FR-Y12) |

## 7. States

| State | Viewer | Tools | Notes |
|---|---|---|---|
| No video | empty, "Open a video" | disabled | |
| Loaded, no prompt | frame | point, box | |
| Tracking | live masks | prompts allowed on frames outside the running range; Cancel visible | one GPU job at a time |
| Tracked | masks | all | |
| Final running | masks (Draft view) | review only; new tracking disabled | UI usable |
| Exporting | | | Cancel visible |
| Error | message bar | | text from section 9 |

## 8. Performance rules (requirements)

| Rule | Value | Test |
|---|---|---|
| Scrub latency, p95 | ≤ 33 ms | T-P03 |
| UI thread blocked | ≤ 100 ms | T-U01 |
| Cancel response | ≤ 1 s tracker, ≤ 2 s matting | T-U02 |
| First mask after click | ≤ 0.5 s | T-P01 |
| Undo/redo | immediate for brush strokes | T-U03 |

## 9. Messages (exact text; wording is JUDGMENT)

| Trigger | Text |
|---|---|
| VFR source | "This video has a variable frame rate. The matte will have one frame per source frame at a constant rate." |
| Rotation tag | "This video is rotated by {deg}°. The matte uses the displayed orientation ({w} x {h})." |
| HDR/Log or 10-bit | "This video is {10-bit / HDR / Log}. The preview is approximate; the matte is not affected." |
| No colour tags | "This video has no colour information." |
| No supported GPU | "AI features need an NVIDIA GPU with at least 4 GB of memory. Found: {gpu}." |
| Driver too old | "The NVIDIA driver is older than {min}. Update the driver to use AI features." |
| Output exists | "A file named {name} already exists. Choose another name, or confirm replacing it." |
| VRAM guard refused | "Not enough free GPU memory ({free} GB free, {need} GB needed). Close other programs that use the GPU and try again." |
| GPU out of memory | "The GPU ran out of memory. The job was stopped. Close other GPU programs and try again." |
| Disk would fill | "This export needs about {size}. Only {free} is free. Free some space or choose a lighter preset." |
| Disk full during export | "The disk is full. The export was stopped and the incomplete file was removed." |
| FFmpeg error | "Export failed. Details: {last 20 lines}" with a "Copy details" button |
| Model missing/corrupt | "A model file is missing or damaged. Download it again?" |
| Worker crashed | "The {tracker / matting / export} process stopped unexpectedly. Your prompts and edits are safe. Restart it?" |
| Final started | "Final quality takes about {eta}. You can keep reviewing while it runs." |

## 10. Out of scope for the UI (v1)

Multi-subject layers, timeline editing, themes, localisation, plug-in UI.
