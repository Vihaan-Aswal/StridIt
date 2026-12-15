# StridIt v1.1 — UI/UX Overhaul & De-Design Specification

- **Branch:** `feat/ui-ux-overhaul` (branched from `main` @ `7a18f60`, `v1.0.0`)
- **Status:** Working Design Specification (Pending Owner Review — Zero Code Changes Made)
- **Target Quality Bar:** Studio-grade offline VFX / NLE desktop tool (DaVinci Resolve / Nuke / Linear craft)
- **Hardware & Runtime Constraints:** Windows 10/11 64-bit, `1280×720` logical (1080p @ 150% DPI) through `1920×1080+`, strict `T-U01` watchdog (`0` UI stalls `> 100 ms`), `< 1 ms` dirty-rect brush paint, strict `src/vmt/app/` import boundary (`test_boundaries.py`), bundle caps (`dist <= 4.40 GiB`, `portable.zip <= 2.75 GiB`, `Setup.exe < 2.0 GiB`).

---

## 1. Current-State Audit (Code + Visual Baseline)

Visual baselines were captured offscreen with Segoe UI at `1280×720` and `1920×1080` to `D:\Video Masking Project Downloads\reports\ui_before\` (`01_empty_1280x720.png` through `05_settings_dialog.png`) and cross-referenced against all 29 Python files in `src/vmt/app/` (~9,800 LOC).

### 1.1 Critical Visual & Ergonomic Flaws Observed in "Before" Screenshots
1. **Left `ToolsPanel` Hides Core Pipeline Actions Below the Fold at `1280×720` (`02_active_multisubject_1280x720.png`):**
   - Stacking 5 full-width text tool buttons, a 2-line hint, 2 sliders, `Undo Prompt`, `Clear Prompts`, 3 tracking buttons, a quality combo, and 3 matting buttons inside a `170 px`-wide scroll area pushes `Clear Prompts`, `Track (T)`, `Refine Matte (Final)`, `Refine All Layers`, and `Preview Matte (24f)` **completely off-screen** behind both vertical and horizontal scrollbars. On a 1080p laptop at 150% DPI (`1280×720` logical), a user cannot even see Track or Refine Matte without scrolling.
2. **Timeline Scrubber Crushed to ~17% of Window Width (`02_active_multisubject_1280x720.png`):**
   - `TimelineWidget` (`src/vmt/app/timeline.py:156-246`) packs 8 fixed controls + `center_col` + 3 right-side labels (~730 px minimum fixed width) onto a single `QHBoxLayout`. At `1280 px`, the actual scrub bar + `MaskStateStrip` is compressed to **~220 px**.
3. **Stock Fusion Dark Palette Contrast / Accessibility Failures (`04_export_dialog.png`, `05_settings_dialog.png`):**
   - `QLineEdit` placeholder text in `SettingsDialog` (`AI Models Folder`, `Default Export Folder`) renders near-black on `#16161A` — virtually invisible.
   - Unchecked `QCheckBox` boxes (`De-fringe Preview`, `Keep session data`, `Enable optional guided edge filter`) render as borderless black squares on `#1E1E22`, looking like missing pixels.
   - `App Data & Sessions` helper text in `SettingsDialog` clips vertically on its second line (`"environment override."`).
4. **Layers Panel Truncation & Row Overlap (`02_active_multisubject_1280x720.png`):**
   - At `170 px` width, `"Foreground Talent"` truncates to `"Foregroɩ"` and visually collides with the row frame behind it, while `Vis` and `Lock` waste ~84 px on literal text buttons instead of compact 24×24 icon toggles.
5. **No Viewport HUD or Canvas Context (`02_active_multisubject_1280x720.png`, `03_active_multisubject_1920x1080.png`):**
   - Zero on-canvas indicator for current display mode (`fill`/`outline`/`matte`/`green`/`checkerboard`/`source`), zoom percentage, active tool, or brush size. Users must memorize `M` or dig into `View → Cycle Display Mode`.
6. **Dead Empty State (`01_empty_1280x720.png`):**
   - Flat checkerboard with a single small string (`"Open a video (Ctrl+O) or drop a file here."`) surrounded by disabled chrome and empty sidebars.
7. **Unstructured Dialog Walls (`04_export_dialog.png`, `05_settings_dialog.png`, `queue_dialog.py`):**
   - `ExportDialog` dumps 10 unrelated rows into one flat `QFormLayout` with a full-width `Refine All Layers` button wedged between `Layers` and `Frame range`.
   - `QueueDialog` jams **10 buttons onto a single `QHBoxLayout`** and leaves its 6-column `QTableWidget` at default 100 px column widths.

### 1.2 Structural & Code-Health Hotspots in `src/vmt/app/`
| Metric | Current Count | Primary Hotspots |
|---|---:|---|
| Scattered `.setStyleSheet(` calls | **31** across 9 files | `layers_panel.py` (8), `tools_panel.py` (7), `export_dialog.py` (5), `inspector.py` (4), `about_dialog.py` (2), `timeline.py` (2), `main_window.py` (1), `model_manager_dialog.py` (1), `settings_dialog.py` (1) |
| Stock `QMessageBox` calls | **5** across 4 files | `export_dialog.py:446,469`, `main_window.py:839`, `__main__.py:70-78`, `edit_controller.py:569` |
| Hardcoded muted-text grays | **6 inconsistent hexes** | `#9aa0a6`, `#a0a0b0`, `#b0b5be`, `#b8bec6`, `#b8c0cc`, `#c8c8d4` |
| Duplicated semantic banners | **3 warning / 2 error copies** | `#3a2e18`/`#f6d38b` in `main_window.py`, `inspector.py`, `export_dialog.py`; `#4a1e1e`/`#ffb4b4` in `tools_panel.py`, `export_dialog.py` |
| Raw Unicode pseudo-icons | **16 call sites** | `◀`, `▶`, `⏸`, `▶▶`, `●`, `○`, `⚠`, `−`, `×`, `→` across 8 files |
| `setFocusPolicy` / wheel-guard calls | **0** | Clicking any button/slider steals keyboard focus; wheel inside scroll panels mutates sliders/combos |
| `main_window.py` size | **1,265 lines** | Still houses dark palette, status bar wiring, layout assembly, icon loading, and ~60 controller pass-throughs |

### 1.3 Real Functional/UX Bugs Discovered During Audit
1. **Pan-from-fit zoom jump (`viewer.py:822`):** Panning while `_fit_mode=True` clears `_fit_mode` without copying `self.effective_zoom` into `self._zoom`, snapping zoom abruptly to `1.0`.
2. **Dead `set_space_pan()` (`viewer.py:315, 753`):** Implemented in `ViewerWidget` but never wired from any key handler.
3. **No dirty-state window title or close guard (`main_window.py:1418-1420`):** `_project_dirty` is tracked, yet the title bar never shows `<filename> * — StridIt` and closing with unsaved changes never prompts.
4. **Silent `_dirty_matte_frames` (`main_window.py:298`):** Mask edits after matting mark frames dirty internally, but zero UI surfaces show that mattes are stale.
5. **Stale `ModelManagerDialog._config` (`model_manager_dialog.py:279-281`):** `Locate Models Folder...` updates `MainWindow.config` but never updates `self._config`, so `Open Models Folder` and `refresh_status()` keep using the old path; no `closeEvent` guard stops an active download thread cleanly.
6. **`FirstRunDialog` → `Download AI Models...` race (`__main__.py:109-125`):** Opens `ModelManagerDialog` using the *pre-edit* `cfg.models_dir` before saving the path the user just edited.
7. **`ExportDialog` logic flaws (`export_dialog.py:174-199, 313-319, 458`):** `Alpha mode` & `De-fringe` stay enabled for grayscale `Matte only` presets (`prores422hq_gray`, `png_sequence`, `ffv1_gray`); `Queue mode` stays visible when `Add to Queue...` is disabled; `try_accept()` forgets `layer_mult` in disk-space verification; `Refine All Layers` fires async while the modal dialog stays open.
8. **`AboutDialog` outdated copy (`about_dialog.py:42`):** Still says `"Offline single-subject AI video masking tool"` despite multi-subject layers.
9. **Dead annotation (`main_window.py:238`):** `copy_next_mask_action: QAction` is declared but never instantiated.

---

## 2. Control, Menu & Shortcut De-Design Table (Zero Redundancy)

### 2.1 Exhaustive Control De-Design Audit
| Current Location & Control | Decision | Target Location / Replacement | Rationale & Test Contract Impact |
|---|---|---|---|
| `ToolsPanel`: `Point (+/−)`, `Box (R)`, `Brush (B)`, `Eraser (E)`, `Pan` (5 full-width text buttons) | **REPLACE & RELOCATE** | Slim **48 px Left Tool Rail** (`IconToolButton`, 36×36, crisp SVG icons + shortcut tooltips); add `P` (Point) and `H` (Pan) shortcuts | Reclaims ~122 px horizontal width and eliminates scrollbars. Keep `tools_panel.point_btn`, `.brush_btn`, `.eraser_btn`, `.pan_btn` attributes (and `.box_btn`) for `test_viewer_and_tools.py` & `test_corrections_ui.py`. |
| `ToolsPanel`: `click_hint_label` (2-line text inside narrow sidebar) | **RELOCATE** | Contextual **1-line Top Canvas Options Bar** (only shows active tool's options & concise hint) | Frees ~45 px vertical height on left rail. Keep `.click_hint_label` attribute accessible on `tools_panel` (or mapped to the contextual options bar) to preserve `test_ui_polish.py` / `test_viewer_and_tools.py`. |
| `ToolsPanel`: `brush_size_slider`, `brush_hardness_slider` (always visible even in Point/Box/Pan mode!) | **RELOCATE** | **Contextual Top Canvas Options Bar** (visible only when `Brush` or `Eraser` is active; shows `JumpSlider` + numeric pill + `[` / `]` hint) | Eliminates visual clutter during Point/Box prompting; frees ~90 px vertical space. |
| `ToolsPanel`: `Undo Prompt`, `Clear Prompts` | **RELOCATE** | **Contextual Top Canvas Options Bar** (visible only when `Point` or `Box` is active and frame has prompts) | Prompt controls only appear when relevant. |
| `ToolsPanel`: `◀`, `Track (T)`, `▶` | **RELOCATE** | **Right Dock → Pipeline Strip** (compact segmented pill: `◀ Back` · **`Track`** · `Fwd ▶`) | Separates *canvas drawing tools* (left) from *AI pipeline execution* (right). Keep `.track_btn`, `.track_forward_btn`, `.track_backward_btn` aliases on `tools_panel` for test compatibility. |
| `ToolsPanel`: `Cancel Track`, `Cancel Matte` + `StatusBar`: `Cancel` | **MERGE** | Single unified **Job Progress / Cancel Pill** in the bottom status bar (plus `Esc` shortcut), while the active pipeline button swaps to a subtle `Stop` state | Eliminates two simultaneous cancel buttons. Keep `.cancel_track_btn` / `.cancel_matte_btn` as compatibility aliases or synchronized hidden proxies if referenced by `test_matting_cancel_audit.py`. |
| `ToolsPanel`: `matte_quality_combo`, `Refine Matte (Final)`, `Refine All Layers`, `Preview Matte (24f)` | **RELOCATE & REFINE** | **Right Dock → Pipeline Card** (Quality selector + Primary **`Refine Matte`** button with stale-matte badge + split/overflow menu or compact icon row for `Refine All` & `Preview 24f`) | Zero scrolling at `1280×720`; clearly elevates the primary workflow (`Track → Refine → Export`). Keep all `tools_panel.*` attributes mapped. |
| `ExportDialog`: `Refine All Layers` button (`export_dialog.py:193`) | **REPLACE** | Inline **Stale/Unmatted Warning Callout** with action button that closes dialog with `refine_all_requested=True` (already supported by `ExportController`!) or auto-runs before export | Fixes the awkward async-behind-modal UX while preserving `dlg.refine_all_layers_btn` and `dlg.refine_all_requested` for `test_multisubject_ui.py`. |
| `ExportDialog`: `Queue mode` combo (always shown) | **RELOCATE** | Shown **only** in the Queue footer / popover or enabled only when adding to queue (hidden/collapsed for direct Export) | Removes dead-weight control during normal exports. |
| `LayersPanel`: `Vis` & `Lock` text buttons | **REPLACE** | Compact **24×24 monochrome SVG icon toggles** (eye / eye-off, lock / unlock) + 14×14 circular color dot + truncated-with-tooltip name + **stale-matte amber dot** | Fixes `"Foregroɩ"` truncation and row overlap at `1280×720`. Preserves `name_buttons`, `visibility_buttons`, `lock_buttons`, `swatch_buttons` dicts. |
| `LayersPanel`: `+`, `Rename`, `Delete` footer | **REFINE** | Compact icon+label header/footer (`+ Add Layer` in header, inline double-click rename + pencil/trash icon buttons in footer) | Faster workflow; keeps `add_btn`, `rename_btn`, `delete_btn` attributes and `QInputDialog`/`QColorDialog` hooks for `test_multisubject_ui.py`. |
| `TimelineWidget`: single-row 12-control cram | **REDESIGN (2-Row Dock)** | **Row 1:** Full-width unified custom-painted **`TimelineTrackWidget`** (timecode ruler + In/Out range tint + mask/matte/dirty/keyframe/flicker bands + hover-timecode tooltip + draggable playhead + horizontal zoom, keeping `timeline_bar.slider` synced as a lightweight compatibility control/model). **Row 2:** Transport (`Prev`, `Play/Pause`, `Next`) · `In`/`Out`/`Clear` · `Prev/Next Flagged` & `Prev/Next Key` · Active Layer Pill · Audio (`Mute` icon + `Volume` slider + `"No audio"` state) · Tabular Timecode (`0042 / 0120 · 00:00:01.40`) | Expands scrubber from ~220 px to **~1,240 px (5.6× wider)** at `1280×720` and eliminates strip-vs-slider pixel desync under timeline zoom! |
| `TimelineWidget`: `◀`, `▶`/`⏸`, `▶▶` Unicode buttons | **REPLACE** | Monochrome SVG icons (`step-back`, `play`/`pause`, `step-forward`), `FocusPolicy.NoFocus` | Eliminates mismatched Unicode glyphs and `Space`-key focus-button bug. |
| `TimelineWidget`: `Mute` / `Unmute` text button (`68 px`) | **REPLACE** | Compact **28×28 SVG speaker icon toggle** (`volume-2` / `volume-x`) + distinct disabled `"No Audio"` state (`volume-off`, tooltip `"Source clip has no audio track"`) | Clear distinction between "Clip has no audio" vs "User muted (`Ctrl+M`)". |
| `InspectorPanel`: `Edge Finishing` sliders (`QSlider`) | **UPGRADE** | `JumpSlider` (click-to-jump + double-click-to-reset) + wheel-guard + tabular numeric value readout | Prevents accidental scroll-wheel mutation while scrolling Inspector. |
| `InspectorPanel`: `Warnings` box | **KEEP & POLISH** | Styled amber/red semantic callout cards with vector `alert-triangle` icon, collapsed completely when zero warnings (instead of wasting space on `"No media warnings."`) | Cleaner default state; zero clutter on clean clips. |
| `MainWindow` Menu Bar `TopRightCorner`: `gpu_label` | **REFINE** | Compact **GPU Status Pill** (`● GTX 1650 Ti` green/amber/red dot; rich tooltip with driver/VRAM/NVML details; click opens Hardware tab in Settings) | Keeps `win.gpu_label` (`text().startswith("GPU:")` or `"GPU: ● ..."`) visible for `T-U07` while looking sleek and clickable. |
| `MainWindow` Status Bar: `reveal_export_btn` | **REPLACE WITH TOAST** | Non-blocking **Actionable Toast** (`"Export complete — C9_matte.mov"` with `[Reveal in Explorer]` button), keeping `jobs_label`, `export_progress_bar`, `cancel_job_btn`, `power_label`, `disk_label` clean | Modern, non-intrusive feedback that doesn't permanently occupy status bar width. |
| `MainWindow.copy_next_mask_action` | **REMOVE** | Delete dead unused type annotation | Zero callers anywhere. |
| `ViewerWidget`: no on-canvas HUD | **ADD (Top Canvas Bar)** | Right side of the **`34 px` Top Canvas Bar**: Backdrop switcher (`Overlay` · `Outline` · `Alpha` · `Checker` · `Green` · `Magenta` · `Orig`) + Zoom pill (`Fit` · `100%` · `-` · `+`) + `Hold \` Original` hint. Zero pixels of video obstructed; no translucent child widgets over `ViewerWidget`. | Studio-grade VFX QC workflow without covering 16:9 frame edges or forcing full-canvas repaints on hover. |

### 2.2 Proposed Final Menu Bar Information Architecture
Clean 6-menu desktop hierarchy (preserving all existing `win.*_action` attributes and `win.mask_menu` for test compatibility):
- **`&File`**: Open Video… (`Ctrl+O`), Open Project… (`Ctrl+Shift+O`), Open Recent ▸ *(new)*, —, Save Project (`Ctrl+S`), Save Project As… (`Ctrl+Shift+S`), Close Clip (`Ctrl+W`), —, Export… (`Ctrl+E`), Export Markers… (`Ctrl+Shift+M`), Render Queue… (`Ctrl+Shift+Q`), —, Settings… (`Ctrl+,`), —, Exit (`Alt+F4`).
- **`&Edit`**: Undo (`Ctrl+Z`), Redo (`Ctrl+Y`, `Ctrl+Shift+Z`), —, Copy Mask from Previous Frame (`Ctrl+Shift+C`), Clear Frame Mask (`Delete`), Clear Masks in Range, Fill Mask Gaps in Range.
- **`&Mask`** *(kept as `win.mask_menu` for tests)*: Track Smart (`T`), Track Backward (`Shift+T`), Track Forward (`Alt+T`), —, Lock & Re-Track Span (`Shift+R`), —, Refine Matte (`Ctrl+R`), Refine All Layers, Preview Matte (24f), —, Next Flagged Frame (`Ctrl+Right`), Previous Flagged Frame (`Ctrl+Left`), Next Locked Key (`Shift+Up`), Previous Locked Key (`Shift+Down`).
- **`&Layer`** *(new dedicated menu)*: Add Subject Layer (`Ctrl+Shift+N`), Rename Active Layer (`F2`), Toggle Visibility (`V`), Toggle Lock (`Shift+L`), Delete Active Layer.
- **`&View`**: Zoom Fit (`Ctrl+0` / `F`), Zoom 100% (`1`), Zoom In (`Ctrl+=`), Zoom Out (`Ctrl+-`), —, Display Mode ▸ (`Overlay`, `Outline`, `Alpha Matte`, `Checkerboard`, `Green Screen`, `Magenta Screen`, `Original`), Cycle Display Mode (`M`), Peek Original (Hold `\`), —, Reset Workspace Layout.
- **`&Help`**: Keyboard Shortcuts… (`?`, `F1`), Model Weights…, Copy Diagnostics, —, About StridIt & Licenses….

### 2.3 Unified Shortcut Registry & Collision Verification
- Single source of truth in `src/vmt/app/ui/shortcuts.py` (`ShortcutSpec` dataclass) driving **both** `shell_builder.py` bindings and the searchable `ShortcutsDialog` — making drift impossible.
- **Zero collisions** verified across all 26 test-required keys (`Ctrl+,`, `Ctrl+=`, `Ctrl++`, `Ctrl+-`, `Ctrl+0`, `Ctrl+O`, `Ctrl+S`, `Ctrl+Shift+S`, `Ctrl+E`, `Ctrl+Z`, `Ctrl+Y`, `F1`, `?`, `T`, `Shift+T`, `B`, `E`, `M`, `I`, `O`, `Space`, `J`, `K`, `L`, `,`, `.`) plus new additions (`P` Point, `R` Box, `H` Pan, `F` Fit alias alongside `Z`/`Ctrl+0`, `\` Hold-Original Peek, `F2` Rename Layer, `Delete` Clear Frame Mask, `Ctrl+Shift+O`/`Q`/`M`/`N`).
- **Verified `Shift+T` direction (`shell_builder.py:294-295`):** `T` = `start_tracking("smart")`, `Shift+T` = `start_tracking("backward")`, `Alt+T` = `start_tracking("forward")` — preserved verbatim so zero tracking tests swap direction.
- **Central Text-Input Focus Guard:** Bare `Delete` and all single-key shortcuts (`P`, `R`, `B`, `E`, `H`, `V`, `F`, `Z`, `1`, `\`, `Space`, `J`, `K`, `L`, `,`, `.`, `I`, `O`, `M`, `T`, `[`, `]`) route through a central guard that no-ops whenever `isinstance(QApplication.focusWidget(), (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit))` — so typing in a layer rename box, search box, or spinbox never wipes a frame mask or triggers playback.
- **Rule:** Actions that already have a `QAction.setShortcut(...)` are **never** double-registered as a `QShortcut` (fixing the current `Shift+R` / `Ctrl+Left` / `Ctrl+Right` `\t` text-hint hack in `shell_builder.py:121-132`).

---

## 3. Design System & UI Architecture (`src/vmt/app/ui/`)

### 3.1 Modular Architecture
Create a self-contained design-system package `src/vmt/app/ui/` with **zero** imports from `workers/`, `torch`, `sam2`, `edgetam`, or `matanyone2` (100% compliant with `test_boundaries.py`):

```text
src/vmt/app/ui/
  __init__.py          # Public re-exports
  tokens.py            # Color ramp, typography, spacing, radii, z-layers, animation durations
  theme.py             # Single global QSS generator + Windows 11 dwmapi dark titlebar helper
  icons.py             # Embedded SVG path registry + QSvgRenderer HiDPI tinting LRU cache
  primitives.py        # JumpSlider, IconToolButton, StatusPill, SectionHeader, WheelGuardFilter, Divider
  motion.py            # Parent-owned QVariantAnimation/QPropertyAnimation helpers (instant in offscreen)
  toasts.py            # Non-blocking stacked ToastManager anchored to MainWindow bottom-right
  empty_state.py       # Rich Empty-State card (Drop target, Open Video, Open Project, Recent Clips)
  shortcuts.py         # Single-source-of-truth ShortcutSpec registry (feeds QActions, QShortcuts, ShortcutsDialog)
  dialogs_base.py      # StyledDialog base + styled confirm/alert/error/crash helpers replacing QMessageBox
```

- **Impact on `main_window.py` & `shell_builder.py`:** Removes `apply_dark_palette`'s ad-hoc palette hacks (delegating to `ui/theme.py` while keeping `apply_dark_palette` exported for `test_hidpi_tu07.py`), eliminates all 31 scattered inline `.setStyleSheet(...)` calls (except dynamic per-layer swatch/badge color helpers that tests inspect), and shrinks `main_window.py` by ~250–350 lines.

### 3.2 Visual Tokens (Color, Typography, Spacing)

#### Achromatic Color System (Color-Accurate VFX Surround)
Current `apply_dark_palette` uses a cool blue-tinted dark gray (`#1E1E22` / `#2D2D34`), which subtly shifts perception of warm skin tones and edge spill during de-fringing. StridIt v1.1 switches to a **strictly neutral achromatic ramp** (`R == G == B`) for all canvas and panel surfaces, reserving color strictly for semantic meaning and subject layers:

| Token | Hex | Role |
|---|---|---|
| `BG_CANVAS` | `#121212` | Viewport matte surround (true neutral gray, zero chroma) |
| `BG_APP` | `#181818` | Main window shell / splitter groove |
| `BG_SURFACE` | `#1E1E1E` | Side panels, timeline dock, dialog body |
| `BG_ELEVATED` | `#262626` | Cards, input fields, floating HUD pills, menus |
| `BG_HOVER` | `#2F2F2F` | Button/row hover |
| `BG_ACTIVE` | `#383838` | Pressed state, active non-accent selection |
| `BORDER_SUBTLE` | `#2A2A2A` | Hairline 1 px panel/card separators |
| `BORDER_DEFAULT` | `#3A3A3A` | Input borders, unchecked checkbox borders (fixes invisible checkboxes!) |
| `BORDER_STRONG` | `#525252` | Hovered inputs, splitter handle hover |
| `TEXT_PRIMARY` | `#EBEBEB` | Primary labels, active values (13.4:1 contrast on `#1E1E1E`) |
| `TEXT_SECONDARY` | `#A3A3A3` | Field labels, secondary metadata (6.4:1 contrast) |
| `TEXT_MUTED` | `#737373` | Placeholders, disabled text (fixes invisible `QLineEdit` placeholders!) |
| `ACCENT_PRIMARY` | `#3B82F6` | Primary CTA (`Track`, `Refine Matte`, `Export`), active tool indicator, focus ring |
| `ACCENT_HOVER` | `#60A5FA` | Primary CTA hover |
| `ACCENT_SUBTLE` | `#1E3A5F` | Checked button fill / active row tint |
| `SEMANTIC_SUCCESS` | `#22C55E` | GPU ready dot, verified weights, export complete |
| `SEMANTIC_WARNING` | `#F59E0B` | Stale matte badge, flagged flicker tick, battery warning, media warning |
| `SEMANTIC_DANGER` | `#EF4444` | Errors, destructive delete/clear, disk-full alert |
| `SEMANTIC_LOCKED` | `#FACC15` | Locked keyframe ticks on timeline |

- **Multi-subject layer palette** remains high-contrast and distinct from neutral chrome (`#EF4444`, `#38BDF8`, `#4ADE80`, `#F59E0B`, `#C084FC`, `#FB7185`, `#2DD4BF`, `#FACC15`).

#### Typography & Spacing Grid
- **UI Font Stack:** `"Segoe UI Variable Text", "Segoe UI", sans-serif` (Win11 native variable font with automatic Win10 fallback).
  - Panel Header: `11px`, `DemiBold (600)`, uppercase, `letter-spacing: 0.06em`, `TEXT_SECONDARY`.
  - Body / Controls: `12.5px` (`9.5pt`), `Regular (400)`.
  - Dialog Title: `15px`, `SemiBold (600)`.
  - Helper / Caption: `11px`, `TEXT_SECONDARY`.
- **Tabular Monospace Stack:** `"Cascadia Mono", "Consolas", monospace` with fixed-width formatting for all live numbers (timecode `0042 / 0120 · 00:00:01.40`, zoom `100%`, brush `24 px`, feather/choke/gamma readouts, ETA, VRAM/disk free) — zero horizontal jitter during playback or scrubbing.
- **Spacing & Radius Grid:** Strictly `4 px` base unit (`4 / 8 / 12 / 16 / 24 px`). Border radius: `4 px` (inputs, compact icon buttons), `6 px` (buttons, cards, menus), `8 px` (floating HUD pills, toasts, dialogs).

#### Data-Backed Icon Engine Decision: `QtSvg` vs `QPainterPath`
- **Measured Footprint (`.venv` & existing frozen `dist\StridIt`):**
  - `Qt6Svg.dll` (`595.3 KB`), `qsvgicon.dll` (`70.8 KB`), and `qsvg.dll` (`38.8 KB`) are **already present** inside `D:\Video Masking Project Downloads\build\dist\StridIt`!
  - Adding `PySide6.QtSvg` (`QtSvg.pyd`) adds only **`113.8 KB` (`0.11 MB`)** uncompressed (`~40 KB` inside Inno Setup `Setup.exe`).
- **Decision: Use `PySide6.QtSvg.QSvgRenderer` + HiDPI `QPixmap` LRU cache (`ui/icons.py`).**
  - Store ~35 crisp 24×24 stroke-based (1.75 px stroke, round caps/joins, Lucide-style) SVG strings directly in `ui/icons.py` (zero loose icon files to package).
  - Render once per `(name, size_px, color_hex, dpr)` into a `QPixmap` with `devicePixelRatio` set, cached in an `lru_cache(maxsize=256)`.
  - **Why this beats raw `QPainterPath`:** Standard SVG syntax is 5× faster to author/preview/iterate, supports complex multi-path icons effortlessly, costs effectively **0.0001 GiB** in the frozen bundle, and hits RAM cache in `< 0.01 ms` on repaint.

### 3.3 Styling the "Forgotten 10%" of Qt Chrome & Global Ergonomics
- **Native Windows 11 Dark Titlebar (`ui/theme.py`):** Call `dwmapi.DwmSetWindowAttribute(hwnd, 20, 1)` (`DWMWA_USE_IMMERSIVE_DARK_MODE`, with fallback to attribute `19` on older Win10 builds) on `MainWindow` and every `StyledDialog` `showEvent`. Zero fragile frameless `WM_NCHITTEST` hacks; native Windows Snap Layouts, drop shadow, and DPI handling stay 100% intact.
- **Global QSS Coverage:** Explicitly style `QMenuBar`, `QMenu` (right-aligned muted shortcut text, 6 px radius, subtle border), `QScrollBar` (thin 6 px hover-expanding neutral thumb, zero arrow buttons), `QComboBox` + `QAbstractItemView` popup, `QToolTip` (`BG_ELEVATED` + `BORDER_STRONG` + shortcut badge), `QSplitter::handle` (1 px subtle line, accent highlight on hover), `QCheckBox` (16×16 visible `BORDER_DEFAULT` box + SVG checkmark), `QSpinBox`, `QProgressBar` (4 px sleek track), and `QPushButton:focus` (clean 1.5 px `ACCENT_PRIMARY` focus ring only on keyboard focus).
- **Global Ergonomic Guards (`ui/primitives.py`):**
  - `FocusPolicy.NoFocus` on all transport, tool-rail, and layer icon buttons (eliminates the `Space`-key button-click trap).
  - `WheelGuardFilter` installed on every `QSlider`, `QComboBox`, and `QSpinBox` inside scrollable panels: ignores `QEvent.Wheel` unless the widget explicitly has keyboard focus, passing the wheel cleanly to the parent `QScrollArea`.
  - `JumpSlider(QSlider)`: left-click jumps immediately to the exact clicked value (no Fusion `pageStep` lag), drag scrubs smoothly, and **double-click resets to default** (e.g., `Feather → 0.0`, `Choke → 0.0`, `Gamma → 1.00`, `Volume → 100%`).
  - **Zero `setStyleSheet()` on hot paths:** State changes (`hover`, `checked`, `disabled`, `dirty`, `stale`) use Qt dynamic properties (`widget.setProperty("stale", True)` + `polish()`) ONLY on discrete state transitions — never inside `paintEvent`, `mouseMoveEvent`, or scrub callbacks.

### 3.4 Motion & Animation Specification (`T-U01`-Safe)
All animations are parent-owned `QVariantAnimation` / `QPropertyAnimation` instances using `QEasingCurve.OutCubic` (110–180 ms), automatically snapping to duration `0 ms` when `QT_QPA_PLATFORM == "offscreen"` or when Windows `SPI_GETCLIENTAREAANIMATION` is disabled.

- **Hard Ban on `QGraphicsOpacityEffect`:** `QGraphicsOpacityEffect` is strictly forbidden across the entire UI (it allocates offscreen pixmaps every frame and causes Qt backing-store stalls). Instead:
  - `StyledDialog` entrance uses native `QWidget.windowOpacity`.
  - Toasts and the Drag-Drop scrim animate a float `_alpha` property directly inside `paintEvent` (`painter.setOpacity(self._alpha)`).

| Interaction | Property Animated | Duration | Easing | Watchdog Safety |
|---|---|---:|---|---|
| Toast enter / exit | Paint `_alpha` `0→1` + Y-offset `12→0 px` | `160 ms` | `OutCubic` | Lightweight overlay paint (`< 0.3 ms/frame`), no `QGraphicsOpacityEffect` |
| Drag-and-drop overlay fade | Paint `_alpha` `0→1` (`WA_TransparentForMouseEvents`) | `110 ms` | `OutCubic` | Only active during drag events |
| Stale-matte indicator highlight | Subtle border/dot alpha `0.6↔1.0` (single 1-shot highlight on edit, NOT continuous timer) | `180 ms` | `InOutQuad` | One-shot only — zero idle timer overhead |
| Progress bar value smoothing | `value` interpolation on determinate jobs | `120 ms` | `OutCubic` | Only updates on discrete IPC progress ticks |
| Dialog entrance | Native `windowOpacity` `0.0→1.0` (no geometry resize) | `120 ms` | `OutCubic` | Non-blocking; zero layout thrash |

**Hard Rule:** Zero animations ever trigger during active brush painting (`mouseMoveEvent`) or timeline scrubbing (`_on_timeline_scrub`), guaranteeing `< 1 ms` dirty-rect brush paint and `0` `T-U01` stalls `> 100 ms`.

---

## 4. Workspace Layout, 5 States & Interaction Flows

### 4.1 Responsive Pixel Budgets (`1280×720` Logical & `1920×1080`)
To guarantee `>= 64%` viewport area at `1280×720` with **zero horizontal scrollbars** and **zero clipped controls**, while keeping `tools_panel`, `viewer_panel`, and `inspector_panel` as strict left-to-right horizontal siblings (preserving `T-U07`'s `tools_panel.geometry().right() < viewer_panel.geometry().left() < inspector_panel.geometry().left()` invariant):

```text
+---------------------------------------------------------------------------------+
| MenuBar: File  Edit  Mask  Layer  View  Help        [● GPU: GTX 1650 Ti (4GB)] | 28px
+----+-------------------------------------------------------+--------------------+
|    | Top Canvas Bar (34px): [Tool opts]  [Overlay|Alpha|..|Orig] [Fit|100%]    | 34px
| T  +-------------------------------------------------------+--------------------+
| O  |                                                       | ┌─ PIPELINE ─────┐ |
| O  |                                                       | │ [◀][Track][▶]  │ | ~115px
| L  |                  VIEWPORT CANVAS                      | │ Quality [0.42] │ | (pinned)
|    |               (#121212 neutral bg)                    | │ [Refine Matte] │ |
| R  |                                                       | └────────────────┘ |
| A  |        Zero permanent overlays on video pixels        | ┌─ LAYERS ───────┐ |
| I  |    (transient click-through brush pill / drop scrim)  | │ ● Talent  👁 🔒│ | ~140px
| L  |                                                       | │ ● Prop    👁 🔒│ | (internal
|    |                                                       | │ [+ Add]  ✎  🗑 │ |  scroll)
|48px|                   ~932 × 558 px                       | └────────────────┘ |
|    |                 (72.8% W × 60.4% area)                | ┌─ INSPECTOR ────┐ |
|    |                                                       | │ Edge Finishing │ | flex
|    |                                                       | │ ▸ Clip Meta*   │ | (scroll)
|    |                                                       | └────────────────┘ |
+----+-------------------------------------------------------+--------------------+
| TIMELINE ROW 1: [Unified Custom-Painted TimelineTrackWidget: Ruler+Strip+Head]  | 30px
| TIMELINE ROW 2: [◀ ▶ ▶▶] [In][Out][×] [⚑◀ ⚑▶] [● Talent] [🔊 ━━━] 0042/0120    | 34px
+---------------------------------------------------------------------------------+
| StatusBar: [● Idle / Progress Bar + Stop]                        [Disk: 364 GB] | 24px
+---------------------------------------------------------------------------------+
* Clip Metadata auto-collapses when window height < 820 px so Edge Finishing fits without overflow.
```

| Viewport Resolution | Left Tool Rail (`tools_panel`) | Center Viewport (`viewer_panel`) | Right Studio Dock (`inspector_panel` host) | Timeline (2 rows) | Viewport Area % |
|---|---:|---:|---:|---:|---:|
| **`1280 × 720` (1080p @ 150%)** | `48 px` (fixed) | **`932 × 558 px`** | `288 px` (Pipeline `~115 px` pinned + Layers `~140 px` + scrollable Inspector w/ Clip Metadata collapsed) | `64 px` total | **72.8% W / 60.4% total area** |
| **`1920 × 1080` (100% DPI)** | `48 px` (fixed) | **`1,520 × 918 px`** | `340 px` (all 3 sections expanded cleanly) | `64 px` total | **79.2% W / 67.3% total area** |

- **Right Studio Dock Vertical Budget (`1280×720`):** Interior height after menu bar (`28 px`), timeline (`64 px`), and status bar (`24 px`) is `~570–600 px`. Pinning the Pipeline Card (`~115 px`, never scrolls away), bounding Layers to `~130–160 px` with internal scroll for 4+ layers, and putting Inspector in a scrollable bottom section with **Clip Metadata collapsed by default when window height `< 820 px`** prevents relocating left-panel overflow into the right dock while keeping all three widgets simultaneously `isVisible() == True` for tests.
- **Key `T-U07` Note:** `tools_panel` (48 px icon rail), `viewer_panel` (center), and `inspector_panel` (right dock containing Pipeline + Layers + Inspector) sit directly in the horizontal `QSplitter` — guaranteeing `tools_panel.geometry().right() < viewer_panel.geometry().left() < inspector_panel.geometry().left()` at all 4 DPI scales (`1.0`, `1.25`, `1.5`, `2.0`).
- **Persisted Layout & Reset:** Save splitter sizes and right-dock section collapse states in `AppConfig` (or `workspace_layout.json` under `data_root`), with **`View → Reset Workspace Layout`** restoring defaults cleanly.

### 4.2 Designing All 5 Application States
1. **Empty State (No Clip Loaded):**
   - Centered dark elevated card (`420 × 280 px`) over `#121212` canvas: subtle StridIt vector mark, `"Drop a video or project here"`, primary **`Open Video…`** (`Ctrl+O`) + secondary **`Open Project…`** buttons, supported formats line (`MP4 · MOV · MKV · AVI · .stridit.json`), and up to 4 clickable **Recent Files** rows (persisted in `config.json`, gracefully skipping missing files).
   - Tool rail & timeline controls render cleanly disabled (muted `35%` icon opacity, zero noisy tooltips or error borders).
2. **Ready-but-Unmasked State (Clip Open, Zero Prompts/Masks on Active Layer):**
   - Full video frame visible; subtle dismissible top-canvas pill: `"Click subject to add foreground prompt · Right-click to exclude · Press R for box"`.
   - `Track` and `Refine Matte` buttons visibly enabled/disabled with crisp tooltips explaining what's needed (`"Add at least one prompt on this layer to track"`).
3. **Active / Filled State (Masks & Mattes Present):**
   - Multi-subject overlays rendered with active layer highlighted and inactive visible layers softly tinted; zoom-independent **screen-space prompt dots** (`5 px` radius green `+` / red `−` with 1.5 px white ring + dark drop shadow, never ballooning at 400% zoom or vanishing at 25% zoom).
   - Tight dirty-rect **zoom-scaled brush/eraser cursor ring** with live floating `[24 px · 80%]` HUD pill for `700 ms` whenever `[` / `]` or `Shift+[` / `Shift+]` is pressed.
4. **Loading / Progress States (Indeterminate & Determinate):**
   - **Indeterminate** (model cold-load, proxy generation, project open): Animated sleek 3 px accent shimmer bar in status bar + `"Loading EdgeTAM model…"` + `[Stop]` button; interactive canvas remains scrollable/zoomable (`T-U01`).
   - **Determinate** (tracking, chunk matting, export): Crisp percentage + frame counter + `s/f` throughput + `ETA` + thermal-slowdown amber pill if triggered + single `[Stop]` button.
5. **Error / Warning / Locked / Stale-Matte States:**
   - **Stale Matte (`_dirty_matte_frames` non-empty):** Amber dot on the affected layer row in `LayersPanel`, amber tick overlay on `MaskStateStrip` for dirty frames, and subtle amber accent indicator on `Refine Matte` (`"Refine Matte (12 stale)"`).
   - **Locked Layer:** Soft translucent banner on canvas options bar (`"Layer 'Background Prop' is locked — unlock in Layers to edit"`) + lock icon on layer row; attempting to paint triggers a non-blocking 2 s toast instead of a modal popup.
   - **Errors & Warnings:** Actionable toast for transient warnings (locked edit, no flagged frames, no audio); styled `StyledDialog` for blocking errors with exact remediation steps (`Copy Diagnostics` when relevant).

### 4.3 Viewport, Timeline & Context Menu Upgrades
- **Viewport (`viewer.py`) & Top Canvas Bar:**
  - **Cursor-anchored wheel zoom** (fixes center-only zoom), **fixed pan-from-fit** (copies `effective_zoom` to `_zoom` before disabling `_fit_mode`), **Middle-drag pan** + **`H` Pan tool** (preserving instant `Space` = Play/Pause with zero tap-vs-hold latency), **`F` Fit / `1` 100%**, and **hold `\` for instant Original peek** (swaps display mode to `"source"` on `KeyPress` and restores previous mode on `KeyRelease` with zero composite rebuild lag).
  - **7-Mode Matte QC Backdrop Switcher & Zoom Controls** live on the **right side of the `34 px` Top Canvas Bar** (`Overlay` / `Outline` / `Alpha` / `Checker` / `Green` / **`Magenta`** / `Original` + `Fit` / `100%` / `-` / `+`), leaving 100% of video pixels unobstructed and avoiding translucent hover compositing over `ViewerWidget`.
  - **Transient Click-Through Overlays Only (`WA_TransparentForMouseEvents`):** The `700 ms` brush-size pill (`[24 px · 80%]`) and the drag-and-drop scrim (`"Drop to open video or project"`, active even when a clip is already open) are click-through and painted via `_alpha` in `paintEvent` (no `QGraphicsOpacityEffect`).
- **Timeline (`timeline.py`):**
  - 2-row dock with a **single unified custom-painted `TimelineTrackWidget`** in Row 1 rendering the timecode ruler, In/Out range tint, mask/matte/dirty/keyframe/flicker bands, hover-timecode tooltip, and draggable playhead in one shared coordinate system — eliminating pixel drift under **horizontal timeline zoom** (`Ctrl+Wheel` over timeline + mini zoom controls). `timeline_bar.slider` remains synced as a lightweight compatibility control/model (`width >= 50` for `T-U07`).
  - Row 2 hosts Transport, `In`/`Out`/`Clear`, **Prev/Next Flagged Flicker** (`⚑◀` / `⚑▶`), **Prev/Next Locked Key** (`◆◀` / `◆▶`), Active Layer Pill, **3-state Audio control** (`Active` / `Muted` / `No Audio Track`), and tabular timecode.
  - Right-click context menu on `TimelineTrackWidget` upgraded with vector icons and shortcuts (`Clear Frame Mask`, `Copy Previous Frame`, `Lock & Re-Track Span`, `Clear Range`, `Fill Mask Gaps`).

---

## 5. Every Dialog & Secondary Surface Redesign Plan

All dialogs inherit from `StyledDialog` (`src/vmt/app/ui/dialogs_base.py`): Windows 11 dark titlebar, `20 px` outer padding, `12 px` section spacing, subtle header subtitle, consistent right-aligned button footer (`Secondary` | `Cancel` | **`Primary`**), and `WheelGuardFilter` on all inputs.

| Dialog / Surface | Key Redesign & Bug Fixes |
|---|---|
| **`ExportDialog`** (`export_dialog.py`) | Reorganize into **3 clean cards**: (1) *Format & Output* (`Output mode` segmented toggle: `Matte` / `Composite` / `Alpha Video`, `Preset`, `Quality`, contextual `Alpha Mode` & `De-fringe` **hidden/disabled automatically for grayscale matte presets**); (2) *Scope & Layers* (`Frame range`, `Layers` scope, inline stale/unmatted callout replacing the awkward mid-form `Refine All Layers` button); (3) *Destination & Summary* (`Path + Browse`, tabular size/time estimate + disk-space bar with **fixed `layer_mult` check in `try_accept()`**). Move `Queue mode` into an expandable/contextual row when queuing. |
| **`QueueDialog`** (`queue_dialog.py`) | Stretch `Label / Project` and `Notes / Error` columns (`ResizeToContents` on status/progress); replace the cramped 10-button single row with a **Top Toolbar** (`Start Queue`, `Cancel Current`, `Cancel All`, `Add Current Project`) and **Row/Selection Footer** (`▲`, `▼`, `Retry`, `Remove`, `Clear Finished`, `Open Output`). |
| **`SettingsDialog`** (`settings_dialog.py`) | Convert to a clean **Left Category Rail / 3-Tab layout** (`Storage Paths` — keeping `"Storage Paths"` group title for `test_ui_model_manager.py` — `Processing`, `Hardware`) inside a `QScrollArea` so it never clips at 150% DPI. Fix invisible placeholder text & clipped helper labels. |
| **`FirstRunDialog`** (`first_run_dialog.py`) | Crisp onboarding card with StridIt icon, 3-step summary, clean storage path picker, and **fix `__main__.py` so clicking `Download AI Models...` saves edited paths first** before opening `ModelManagerDialog`. |
| **`ModelManagerDialog`** (`model_manager_dialog.py`) | Per-model status cards (Name, License badge, Size, SHA-256 Verified green pill or Download/Resume primary CTA + inline progress bar). **Fix stale `self._config` on `Locate Models Folder...`** and add `closeEvent` guard to cancel/confirm active downloads cleanly. |
| **`MarkerExportDialog`** (`marker_export_dialog.py`) | Clean card with format selector, marker-kind rows with tabular count pills (`Scene Cuts [4]`, `Flagged Flicker [2]`, `Locked Keys [7]`), and disabled OK state when total = `0`. |
| **`ShortcutsDialog`** (`shortcuts_dialog.py`) | Add **live search/filter box** at top, category pills, keycap-styled shortcut badges, and auto-populate from `ui/shortcuts.py` (fixing missing `Ctrl+0`, `Ctrl+,`, `Alt+Left/Right`, `Wheel`/`Middle-drag`). |
| **`AboutDialog`** (`about_dialog.py`) | Update outdated description to reflect **multi-subject** rotoscoping/matting, add version/license pill badges (MIT, Apache-2.0, S-Lab 1.0 Non-Commercial, GPL-3.0 external FFmpeg), and styled monospace license viewer. |
| **Crash / Diagnostics Dialog** (`__main__.py`) | Replace raw `QMessageBox(Critical)` with `StyledDialog` featuring clean summary, collapsible traceback viewer, `[Copy Diagnostics]`, `[Open Logs Folder]`, and `[Close]`. |
| **All `QMessageBox` Replacements** | Replace remaining 4 `QMessageBox` calls (`export_dialog.py:446,469`, `main_window.py:839`, `edit_controller.py:569`) with `dialogs_base.show_warning` / `show_confirm` / `show_error`. *(Verified: **0** `QMessageBox` monkeypatches in `tests/`!)* |

---

## 6. Independent Critique & Original Agent Additions

### 6.1 Seed Ideas Challenged, Refined, or Rejected
1. **Challenged — `Space`-drag pan vs `Space` Play/Pause:**
   - The seed list suggested `Space`/middle-drag pan. However, `Space` is **already** Play/Pause (`test_ui_model_manager.py` asserts `Space` is bound, and every NLE user expects instant `Space` playback). Overloading `Space` with hold-to-pan introduces a 150 ms tap-vs-hold playback delay that feels sluggish.
   - **Refinement:** Keep `Space` 100% instant Play/Pause; support **Middle-drag pan** (standard in Resolve/Nuke/Blender), **`H` Pan tool** (plus `Alt+Left-drag` quick pan), and delete the dead `set_space_pan()` code.
2. **Resolved with Data — `QtSvg` vs `QPainterPath`:**
   - Instead of hand-coding `QPainterPath` to avoid `Qt6Svg.dll` bloat, inspecting `dist\StridIt` proved `Qt6Svg.dll` (`595 KB`), `qsvgicon.dll` (`71 KB`), and `qsvg.dll` (`39 KB`) are **already bundled**. Adding `QtSvg.pyd` costs only **`113.8 KB`**, making `QSvgRenderer` + cached `QPixmap` the clear engineering winner.
3. **Refined — Left Tool Rail + `T-U07` Geometry Constraint:**
   - Auditing `test_hidpi_tu07.py` revealed `tools_panel.geometry().right() < viewer_panel.geometry().left() < inspector_panel.geometry().left()`. Keeping `LayersPanel` stacked under a 48 px tool rail would either break `LayersPanel` width or break the 48 px rail.
   - **Refinement:** Make `tools_panel` the 48 px Left Tool Rail, `viewer_panel` the center canvas, and host **Pipeline + Layers + Inspector** inside the Right Studio Dock (`inspector_panel` sibling column) — giving the viewport **72.8% width at `1280×720`** while satisfying `T-U07` across all 4 DPI scales.
4. **Refined — Animation Discipline:**
   - Avoid continuous/looping `QPropertyAnimation` timers (e.g., pulsing stale badges) — use **one-shot 110–180 ms transitions** only on discrete UI events so idle CPU usage stays at 0% and `T-U01` stays rock-solid.

### 6.2 Original High-ROI Additions Discovered from the Codebase
1. **2-Row Timeline Dock:** Uncrushes the scrubber from ~220 px to ~1,240 px (**5.6× wider**) at `1280×720` — the single highest-impact daily usability upgrade in the entire app.
2. **Contextual Top Canvas Options Bar:** Shows brush size/hardness ONLY for Brush/Eraser and prompt actions ONLY for Point/Box, eliminating the left-panel vertical overflow completely.
3. **7th Backdrop Mode — `Magenta` Screen:** Essential for VFX artists rotoscoping foliage, outdoor scenes, or green-screen spill where `Green` backdrop hides edge errors.
4. **Unsaved-Changes Guard & Dynamic Window Title (`<clip> * — StridIt`):** Fixes silent loss of unsaved prompt/keyframe edits on window close (`main_window.py:1418`).
5. **Recent Clips / Projects List in Empty State & `File → Open Recent`:** Cuts daily re-open friction to one click.
6. **Fixing 5 Real Pre-Existing UI Bugs in the Same Pass:** Pan-from-fit zoom snap (`viewer.py:822`), invisible Fusion `QLineEdit` placeholders & `QCheckBox` borders, stale `ModelManagerDialog._config` + missing download `closeEvent` guard, `FirstRunDialog` path-save race, and `ExportDialog` `layer_mult` disk check + grayscale alpha-mode hiding.

---

## 7. Phased Execution, Test-Contract & Verification Plan

### 7.1 Wave-by-Wave Implementation Plan
| Wave | Scope | Exact Files Touched |
|---|---|---|
| **Wave 1: Design System & Core UI Layer** | Build `src/vmt/app/ui/` (`tokens.py`, `theme.py`, `icons.py`, `primitives.py`, `motion.py`, `toasts.py`, `shortcuts.py`, `dialogs_base.py`, `empty_state.py`); wire Win11 dark titlebar + global QSS + `WheelGuardFilter`. | `src/vmt/app/ui/*.py` (new), `src/vmt/app/main_window.py` (`apply_dark_palette` delegation) |
| **Wave 2: Workspace, Viewport, Timeline, Layers & Inspector** | 48 px Tool Rail (`tools_panel.py`), Contextual Canvas Options Bar, Viewport HUD + Magenta mode + cursor-anchored zoom + pan-from-fit fix + hold `\` peek + brush HUD + drag-drop scrim (`viewer.py`), 2-row Timeline Dock + timeline zoom + flicker/key nav + 3-state audio (`timeline.py`), Right Studio Dock with Pipeline + icon-based `LayersPanel` + stale-matte indicators + `JumpSlider` `InspectorPanel`, unified menu/shortcut wiring (`shell_builder.py`, `main_window.py`), unsaved-changes close guard, layout persistence + Reset Layout. | `main_window.py`, `viewer.py`, `tools_panel.py`, `layers_panel.py`, `inspector.py`, `timeline.py`, `controllers/shell_builder.py`, `controllers/edit_controller.py`, `core/config.py` (recent files / layout prefs) |
| **Wave 3: Every Dialog & Popup** | Migrate all 8 dialogs + crash dialog + 4 `QMessageBox` calls to `StyledDialog`; fix `ExportDialog`, `QueueDialog`, `SettingsDialog`, `FirstRunDialog`, `ModelManagerDialog`, `ShortcutsDialog`, `AboutDialog`, `MarkerExportDialog`. | `export_dialog.py`, `queue_dialog.py`, `settings_dialog.py`, `first_run_dialog.py`, `model_manager_dialog.py`, `marker_export_dialog.py`, `shortcuts_dialog.py`, `about_dialog.py`, `__main__.py` |
| **Wave 4: Visual Contact Sheet, Watchdog & Packaging Verification** | Full `ruff` + `mypy --strict`, full `pytest` + **3× quiet `serial_watchdog`**, `T-U07` HiDPI matrix, visual inspection of every screen at 100% & 150% DPI, explicitly add `"PySide6.QtSvg"` to `packaging/vmt.spec` (`hiddenimports`) and verify bundle size caps, refresh `docs/assets/stridit-workspace.png` & `docs/assets/stridit-export.png` so `README.md` showcases the new UI, and archive this spec to `Desktop\StridIt_Dev_Archive\` before merging. | `packaging/vmt.spec`, `docs/assets/stridit-workspace.png`, `docs/assets/stridit-export.png`, `tests/` (only the 4 `:checked` inline-style assertions if migrated to QSS dynamic properties + dedicated unsaved-close-guard unit test) |

### 7.2 Test-Contract Preservation Strategy
- **Zero breakage on `QMessageBox`:** Verified **0** `QMessageBox` monkeypatches in `tests/`.
- **Unsaved-Changes Close Guard (Zero `pytest` Hangs):** `MainWindow.closeEvent()` automatically bypasses the interactive unsaved-changes confirmation dialog whenever `QT_QPA_PLATFORM == "offscreen"` or `PYTEST_CURRENT_TEST` is set, while exposing an opt-in flag (`win._prompt_unsaved_on_close_in_tests = True`) for a dedicated unit test verifying the dialog directly.
- **Preserve `QInputDialog` / `QColorDialog` hooks:** Keep `LayersPanel` invoking `QInputDialog.getText` and `QColorDialog.getColor` so `test_multisubject_ui.py:156,169` stay green.
- **Preserve all `MainWindow`, Panel & Dialog attribute contracts:** Keep `tools_panel.*`, `layers_panel.*`, `timeline_bar.*`, `inspector_panel.*`, `viewer_panel.*`, `win.gpu_label`/`jobs_label`/`disk_label`/`power_label`, `win.mask_menu`, `win._shortcuts`, and `"Storage Paths"` `QGroupBox` title intact.
- **Migrate the 4 `:checked` inline `.styleSheet()` assertions cleanly:** `test_viewer_and_tools.py:98-100` and `test_corrections_ui.py:91` assert `":checked" in btn.styleSheet()` — either update those 4 assertions in Wave 2 to check `btn.isChecked()` + global QSS `:checked` rule, OR keep a tiny `:checked` QSS rule on `IconToolButton`. Preserve dynamic hex swatch/badge styles checked by `test_multisubject_ui.py:172,296,300`.
- **Import boundaries (`test_boundaries.py`):** Verified zero forbidden imports (`vmt.workers`, `torch`, `sam2`, `edgetam`, `matanyone2`) and zero identity string literals outside `core/identity.py`.

### 7.3 Visual Verification Contact Sheet (Wave 4 Gate)
Capture to `D:\Video Masking Project Downloads\reports\ui_after\` and inspect every PNG visually before sign-off:
1. Empty State (`1280×720` @ 150% & `1920×1080` @ 100%)
2. Ready-Unmasked State (`1280×720`)
3. Active Multi-Subject Workspace — Brush Mode + Stale-Matte Badge + Flagged Ticks (`1280×720` & `1920×1080`)
4. Active Workspace — Matte QC Modes (`Alpha`, `Checkerboard`, `Magenta`) + Floating HUD + Drag-Drop Scrim
5. Active Loading/Progress State (Determinate matting progress + Stop pill + Toast notification)
6. All 9 Dialogs: `ExportDialog` (Matte vs Alpha Video), `QueueDialog`, `SettingsDialog` (all 3 tabs), `FirstRunDialog`, `ModelManagerDialog`, `MarkerExportDialog`, `ShortcutsDialog` (filtered), `AboutDialog`, and Styled Crash/Confirm Dialogs.
