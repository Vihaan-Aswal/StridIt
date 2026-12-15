# Commercial UI/UX Audit & Sequential Layer Rebuild Roadmap

> **Branch-only working specification** (`feat/ui-ux-overhaul`, StridIt v1.1).  
> Archive or remove this working document before merging `feat/ui-ux-overhaul` into `main`.  
> **Bar:** DaVinci Resolve / Linear / Figma — a \$199 commercial desktop studio product that video editors, motion designers, and VFX artists love opening every day.

---

## 1. Honest Commercial Critique: Why It Still Feels Like a Dev Tool Today

An exhaustive line-by-line audit of every UI file in `src/vmt/app/` (workspace shell, left tool rail, top canvas bar, viewer, right studio dock, timeline, status bar, menus, and all 9 dialogs) reveals four structural defects that immediately betray StridIt as an engineering prototype rather than a paid desktop product.

### 1.1 "Box Soup" (3–4 Nested Levels of 1 px Borders)
- **Workspace Shell (`main_window.py`, `tools_panel.py`, `inspector.py`, `timeline.py`):** Every docked region is wrapped in a rounded `QFrame[role="panel"]` (`border: 1px solid #2A2A2A; border-radius: 6px`), and then every section *inside* `InspectorPanel` (`PipelineCard`, `LayersPanel`, `Edge Finishing`, `Clip Metadata`) is wrapped in a second rounded `QFrame[role="card"]` border, and then every button/combo/pill *inside* those cards has a third 1 px border. Instead of calm studio chrome separated by 1 px hairlines, the eye fights dozens of competing rectangles.
- **Left Tool Rail (`tools_panel.py`, `primitives.py`):** `IconToolButton` draws a 1 px bordered box around all 5 tools at rest (`Point`, `Box`, `Brush`, `Eraser`, `Pan`) inside a bordered 48 px rail. Commercial tools (Resolve, Figma, After Effects) use **borderless ghost icons** at rest and only illuminate the active/hovered tool.
- **Top Canvas Bar (`tools_panel.py`):** The 7 QC backdrop modes (`Overlay`, `Outline`, `Alpha`, `Checker`, `Green`, `Magenta`, `Orig`) are 7 separate individually bordered `QPushButton`s instead of a single unified segmented pill. Next to them sit 4 more individually bordered zoom buttons (`-`, `Fit`, `+`, `1:1`).
- **Timeline Transport (`timeline.py`):** `prev_btn`, `play_btn`, `next_btn`, `in_btn`, `out_btn`, `prev_flagged_btn`, `next_flagged_btn`, `prev_key_btn`, `next_key_btn`, and `mute_btn` all render as separate bordered boxes inside a bordered panel.

### 1.2 Exposed Developer Jargon & Raw Internal Strings
- **Status Bar (`main_window.py`, `track_controller.py`, `matte_controller.py`, `job_state.py`):** Prefixes every status with `JOBS: idle`, `JOBS: Pre-warming EdgeTAM...`, `JOBS: Tracking 45%`, `JOBS: Prompt error — ...`. Real editors expect `Ready`, `Preparing AI tracker…`, `Tracking 45%`, etc.
- **Matting Quality (`tools_panel.py`, `settings_dialog.py`):** Exposes `Standard (0.42 MP)`, `High (0.94 MP)`, `Ultra (2.07 MP)` (and `High Detail (0.94 MP)` / `Ultra / Native (2.07 MP)` inconsistently between dock and Settings). Megapixel budgets are an internal VRAM knob, not editor language.
- **Model Weights Dialog (`model_manager_dialog.py`):**
  - Displays raw internal dict keys `edgetam:` and `matanyone_e:` as form row labels.
  - Dumps `Expected SHA-256: <16-char hex>...` and `(fallback path)` directly into the primary row copy.
  - Shows a disabled gray `Verified` button next to verified models (looks like a broken control instead of a crisp green `Ready` badge).
- **Clip Metadata (`inspector.py`):** Displays raw FFprobe fraction strings like `24000/1001` for frame rate instead of `23.98 fps`, technical labels like `Pixel fmt: yuv420p (8-bit)` and `Display: 1920 × 1080`.
- **Settings Dialog (`settings_dialog.py`):** Exposes `"Enable optional guided edge filter"`, `"Controlled by portable.json beside the executable."`, `"Controlled by environment override."`, and `Power Source: AC` (raw `.upper()`).
- **Render Queue (`queue_dialog.py`):** Displays raw internal `preset_id` (`prores422hq_gray`) and raw lowercase status strings (`pending`, `completed`, `failed`) instead of human preset names and semantic status pills.

### 1.3 Raw Stock Qt Widgets, Missing QSS, & Hardcoded Colors
- **Zero `QTableWidget` / `QHeaderView` QSS in `theme.py`:** Both `QueueDialog.table` and `ShortcutsDialog.table` fall back to raw Fusion stock Qt tables with harsh gridlines, unstyled headers, and cramped default row heights.
- **`QGroupBox` Legends Slicing Borders:** Used in `SettingsDialog` (3 stacked boxes), `FirstRunDialog` (`Storage Locations`), and `ModelManagerDialog` (`Registered Models`) — a hallmark of 2005 Qt engineering tools.
- **Stock OS/Qt Popups in `LayersPanel` (`layers_panel.py`):** Double-clicking or clicking Rename spawns an unstyled stock `QInputDialog.getText`; clicking the color swatch spawns a raw light-mode OS `QColorDialog.getColor`.
- **Broken Empty State in `QueueDialog` (`queue_dialog.py`):** Renders `empty_label` *above* the empty 6-column `QTableWidget`, so when the queue is empty the user sees both a muted sentence AND a giant empty table grid underneath it.
- **Unpolished `ShortcutsDialog` (`shortcuts_dialog.py`):** Uses a raw 3-column `QTableWidget` with no visual keycap badges, no category grouping, no zero-results search state, and styles its `Close` button as `variant="primary"` blue.
- **Unpolished `MarkerExportDialog` (`marker_export_dialog.py`):** Bare `QVBoxLayout` with default cramped margins, generic `OK` button instead of `Export Markers…`, raw `f"{count} marker(s) selected"` pluralization, and silently disables `OK` when 0 markers exist with zero explanation.
- **Hardcoded Non-Token Hex Colors:** Scattered inline stylesheets bypass `tokens.py` in `export_dialog.py` (`#b0b5be`, `#4a1e1e`, `#ffb4b4`, `#a83838`, `#f6d38b`, `#3a2e18`, `#8a6a2b`, `#9aa0a6`), `model_manager_dialog.py` (`#6cd97e`, `#f0b860`, `#f07070`, `#b8c0cc`), `settings_dialog.py` (`#9aa0a6`), `timeline.py` (`#ffb4b4`, `#6b4a52`), `main_window.py` (`#3a2e18`, `#f6d38b`, `#8a6a2b`), and `shell_builder.py` (`#262626`, `#A3A3A3`, `#2A2A2A`).

### 1.4 Missing Commercial Ergonomics & Visual Hierarchy
- **No Top-Level `Export` Button in the Workspace:** Exporting is the #1 terminal goal of the app, yet it is buried inside `File → Export…` (`Ctrl+E`).
- **No Overlay Opacity Slider:** Editors cannot dial mask overlay opacity (e.g., 20%–85%) when checking fine edges in `Overlay` mode.
- **Cramped Right Dock at `1280×720` / `1280×760` (`inspector.py`, `tools_panel.py`):** `PipelineCard` is ~195 px tall (not 115 px) + `LayersPanel` (104–148 px) + `Edge Finishing` (~230 px) leaves almost no room for `Clip Metadata`, forcing scroll/clipping on standard laptop screens.
- **Invisible Sparkles Icon (`tools_panel.py`):** `set_stale_matte_count` sets `make_icon("sparkles", 13, BG_ELEVATED)` when not stale — painting `#262626` on a `#262626` button!
- **Weak Timeline Ruler (`timeline.py`):** `TimelineTrackWidget` is only 28 px tall with unnumbered tick marks and no hover ghost playhead line.
- **`FirstRunDialog` & `AboutDialog`:** `FirstRunDialog` uses an awkward `"Continue / Skip for Now"` button label and generic `film` icon; `AboutDialog` dumps a raw monospace legal wall without a clean tabbed or collapsible disclosure.

---

## 2. Locked Commercial Visual Grammar (Rules Every Layer Must Obey)

Every layer in Section 3 MUST obey these rules strictly. No exceptions.

### 2.1 Surface Hierarchy
| Surface | Token | Hex | Usage |
|---|---|---|---|
| Canvas / Media Well | `BG_CANVAS` | `#121212` | Viewer backdrop, timeline track well, text inputs |
| App Chrome | `BG_APP` | `#181818` | Title bar (DWM `0x00181818`), menu bar, status bar, dialog base |
| Docked Studio Panels | `BG_SURFACE` | `#1E1E1E` | Left rail, top canvas bar, right dock, timeline dock — separated by **1 px `#2A2A2A` hairlines**, NEVER rounded outer boxes |
| Elevated Popovers / Modals | `BG_ELEVATED` | `#262626` | Floating menus, toasts, tooltips, empty-state card, active segmented tab |
| Interactive Hover / Active | `BG_HOVER` / `BG_ACTIVE` | `#2F2F2F` / `#383838` | Hover & pressed fills for ghost and secondary controls |

### 2.2 Strict Border Budget
- **Border ALLOWED:** text/numeric inputs (`QLineEdit`, `QSpinBox`, `QComboBox`), keyboard focus ring (`ACCENT_PRIMARY`), outer shell of a `SegmentedControl`, elevated popovers/toasts/empty-state card, semantic callout banners, primary/destructive CTAs.
- **Border FORBIDDEN:** docked workspace panels (use 1 px hairline dividers between panes), icon-rail / transport / layer-row ghost buttons at rest, individual segments inside a `SegmentedControl`, read-only status text or metadata rows.

### 2.3 Button Taxonomy
1. **Primary (`variant="primary"`):** Solid `ACCENT_PRIMARY` (`#3B82F6`), white semibold text. **Maximum 1 primary CTA per dialog or dock section.**
2. **Secondary (default `QPushButton`):** `BG_ELEVATED` fill, subtle `BORDER_DEFAULT`, `TEXT_PRIMARY`.
3. **Ghost (`variant="ghost"` / `variant="subtle"`):** Transparent background and `border: none` at rest; `BG_HOVER` fill on hover; `ACCENT_SUBTLE` fill + `ACCENT_PRIMARY` icon/text when checked. Default for all rail, transport, zoom, and header icon buttons.
4. **Segmented (`SegmentedControl`):** Single `BG_CANVAS` pill container with 1 px `BORDER_SUBTLE` outer border; individual segments have zero borders, active segment gets `BG_ELEVATED` (or `ACCENT_SUBTLE`) fill.
5. **Destructive (`variant="danger"`):** `SEMANTIC_DANGER_BG` with `#FCA5A5` text; full `SEMANTIC_DANGER` on hover.

### 2.4 Typography & Spacing
- **4 px Grid:** All margins and gaps are multiples of 4 px (`4, 8, 12, 16, 20`).
- **Dialog Rhythm:** `20 px` horizontal / `16 px` vertical outer margins, `12 px` section spacing, `8 px` control spacing, consistent header (title + optional muted subtitle) and footer (divider + right-aligned Cancel / Primary CTA).
- **Type Scale:** Dialog title `15 px / 600`; Body `12 px / 400`; Uppercase section headers `10.5 px / 600` (`letter-spacing: 0.06em`, `TEXT_MUTED`); Metadata/captions `11 px / 400`.
- **Tabular Monospace:** `Cascadia Mono` / `Consolas` for every frame counter, timecode, zoom %, slider readout, file size, and ETA.

### 2.5 Copy & Microcopy Translation Table
| Exposed Dev Jargon (Banned) | Commercial Human Copy (Required) |
|---|---|
| `JOBS: idle` | `Ready` |
| `JOBS: Pre-warming EdgeTAM...` | `Preparing AI tracker…` |
| `JOBS: Loading EdgeTAM model...` | `Loading AI tracker…` |
| `JOBS: Tracking 45%` | `Tracking 45%` |
| `JOBS: Matting 45%` | `Refining matte 45%` |
| `Standard (0.42 MP)` | `Fast (720p)` |
| `High (0.94 MP)` / `High Detail (0.94 MP)` | `Balanced (1080p)` |
| `Ultra (2.07 MP)` / `Ultra / Native (2.07 MP)` | `Full Detail (Native)` |
| `edgetam:` | `Subject Tracker (EdgeTAM)` |
| `matanyone_e:` | `Hair & Edge Refiner (MatAnyone-E)` |
| `Verified` (disabled button) | `Ready` (green `StatusPill`) |
| `Expected SHA-256: <hex>...` | Hidden behind expandable `Technical Details` |
| `(fallback path)` | Muted path tooltip / subtitle |
| `Enable optional guided edge filter` | `Smooth edge transitions` |
| `24000/1001` | `23.98 fps` |
| `Pixel fmt: yuv420p (8-bit)` | `8-bit (yuv420p)` |
| `Power Source: AC` | `AC Power` / `Battery` |
| `prores422hq_gray` (in Queue table) | `ProRes 422 HQ Matte` (human preset label) |
| `Continue / Skip for Now` | `Get Started` |

### 2.6 Banned Patterns
- `QGroupBox` legends slicing borders (use `SectionHeader` / `SectionDivider`).
- Raw unstyled `QTableWidget` for key-value pairs or shortcut lists.
- `QGraphicsOpacityEffect` (violates `T-U01` paint budget).
- Duplicate simultaneous Cancel buttons.
- Hardcoded hex colors outside `src/vmt/app/ui/tokens.py`.
- Stock `QInputDialog` / `QMessageBox` / `QColorDialog` where a studio primitive belongs.
- Rendering an `empty_label` above an empty `QTableWidget` (use `QStackedWidget` to swap table ↔ empty state).

---

## 3. Sequential Layer Rebuild Plan (6 Small, Self-Contained Layers)

One fresh chat per layer. Each layer touches 2–5 files, preserves all test contracts + `T-U01`/`T-U07`, and ends with a 60-second live human dogfood check in `.\.venv\Scripts\python -m vmt.app`.

| Layer | Name | Files Owned | Primary Outcome |
|---|---|---|---|
| **Layer 1** | Visual Grammar & Commercial Component Kit | `ui/tokens.py`, `ui/theme.py`, `ui/primitives.py`, `ui/icons.py`, `ui/dialogs_base.py` | Flat hairline studio chrome, ghost icon buttons, `SegmentedControl`, `KeycapBadge`, `SectionDivider`, styled `QTableWidget` QSS |
| **Layer 2** | Top Workspace Bar, Tool Rail & Viewer Ergonomics | `tools_panel.py`, `viewer.py`, `ui/empty_state.py`, `main_window.py`, `controllers/shell_builder.py` | Borderless tool rail, segmented QC switcher, top-level **Export** CTA, **Overlay Opacity** slider, branded empty state |
| **Layer 3** | Right Studio Dock (Pipeline, Layers & Inspector) | `tools_panel.py`, `layers_panel.py`, `inspector.py` | Flat hairline dock sections, humanized quality labels, inline layer rename + swatch popover, unclipped `1280×720` layout |
| **Layer 4** | Studio Timeline & Status Bar Polish | `timeline.py`, `main_window.py`, `controllers/track_controller.py`, `controllers/matte_controller.py` | Taller timeline with numbered ruler ticks + hover ghost playhead, borderless transport, `Ready` status bar (zero `JOBS:`) |
| **Layer 5** | Primary Workflow Dialogs (Export, Queue, Markers) | `export_dialog.py`, `queue_dialog.py`, `marker_export_dialog.py` | Sectioned Export dialog, stacked empty-state Render Queue with progress bars & pills, polished Marker Export |
| **Layer 6** | Setup, System & Reference Dialogs | `settings_dialog.py`, `model_manager_dialog.py`, `first_run_dialog.py`, `shortcuts_dialog.py`, `about_dialog.py` | Zero `QGroupBox`es, clean Model cards, grouped Keycap Shortcuts, modernized First Run & About |

---

### Layer 1: Visual Grammar & Commercial Component Kit
- **Files owned (5):** `src/vmt/app/ui/tokens.py`, `src/vmt/app/ui/theme.py`, `src/vmt/app/ui/primitives.py`, `src/vmt/app/ui/icons.py`, `src/vmt/app/ui/dialogs_base.py`.
- **Current Ugly State → Paid-Product Target State:**
  - `QFrame[role="panel"]` draws rounded 1 px boxes around docked panes → flat `BG_SURFACE` chrome with 0 px radius and hairline dividers only.
  - `IconToolButton` has 1 px borders at rest → borderless ghost button by default (transparent at rest, `BG_HOVER` on hover, `ACCENT_SUBTLE` when checked).
  - No `SegmentedControl`, `KeycapBadge`, or `SectionDivider` primitives → add clean reusable primitives in `primitives.py`.
  - Zero `QTableWidget` / `QHeaderView` QSS → add sleek dark table + header QSS in `theme.py` (no harsh vertical gridlines, subtle row hover, 32 px row rhythm).
  - Add `export` icon to `icons.py` and consistent `DialogHeader` / `DialogFooter` helpers to `dialogs_base.py`.
- **Invariants & Test Contracts:** Preserve `IconToolButton`, `JumpSlider`, `StatusPill`, `SectionHeader`, `Divider`, `StyledDialog`, `show_warning`/`show_error`/`show_confirm`/`show_crash` signatures; `T-U01` (`<= 100 ms`), zero `QGraphicsOpacityEffect`.
- **60-Second Live Dogfood Checklist:**
  1. Launch `.\.venv\Scripts\python -m vmt.app` — confirm dark title bar, crisp icon, and flat hairline workspace panels with zero rounded outer boxes.
  2. Hover left tool rail icons — confirm borderless ghost hover fill and tight tooltips.
  3. Open `Help → Keyboard Shortcuts` and `File → Render Queue` — confirm dark styled table headers and clean row selection.

---

### Layer 2: Top Workspace Bar, Tool Rail & Viewer Ergonomics
- **Files owned (5):** `src/vmt/app/tools_panel.py`, `src/vmt/app/viewer.py`, `src/vmt/app/ui/empty_state.py`, `src/vmt/app/main_window.py`, `src/vmt/app/controllers/shell_builder.py`.
- **Current Ugly State → Paid-Product Target State:**
  - 7 individually bordered QC mode buttons + 4 bordered zoom buttons → unified `SegmentedControl` for QC modes + borderless ghost zoom cluster.
  - No top-level `Export` button → add compact primary-accent `Export` button on the far right of `TopCanvasBar` (wired to `_on_export_dialog`, enabled when clip loaded).
  - No **Overlay Opacity** control → add compact opacity slider (`15%–90%`, default `45%`) in `TopCanvasBar` when in `Overlay` mode, wired to `ViewerWidget.set_overlay_opacity(float)` (LUT-fast in `_compose_overlay_region`).
  - `EmptyStateOverlay` uses generic `film` icon → use vector StridIt brand mark, cleaner drag-and-drop affordance, and compact recent-files list.
  - `gpu_label` uses hardcoded inline stylesheet → use clean `StatusPill` with subtle dot indicator.
- **Invariants & Test Contracts:** Preserve `T-U07` sibling geometry (`tools_panel < viewer_panel < inspector_panel`), `top_canvas_bar.qc_buttons` dict, `zoom_fit_btn`/`zoom_100_btn` attributes, `T-U01` (`<= 100 ms`).
- **60-Second Live Dogfood Checklist:**
  1. Launch app cold — confirm centered branded Empty State card and clean top bar with disabled `Export` button.
  2. Open a clip — confirm `Export` button activates, QC modes render as one seamless segmented pill, and dragging the **Overlay Opacity** slider smoothly adjusts mask transparency without lag.
  3. Hold `\` to peek Original and press `M` to cycle modes — confirm segmented pill stays synced.

---

### Layer 3: Right Studio Dock (Pipeline, Layers & Inspector)
- **Files owned (3):** `src/vmt/app/tools_panel.py` (`PipelineCard`), `src/vmt/app/layers_panel.py`, `src/vmt/app/inspector.py`.
- **Current Ugly State → Paid-Product Target State:**
  - 4 nested `role="card"` boxes inside a bordered `InspectorPanel` → flat hairline sections separated by `SectionDivider`s (zero nested card borders).
  - `PipelineCard` ~195 px tall + invisible `BG_ELEVATED` sparkles icon + `Standard (0.42 MP)` jargon → compact ~130 px pipeline section with unified segmented Track bar, humanized quality labels (`Fast (720p)` / `Balanced (1080p)` / `Full Detail`), and visible icon contrast.
  - `LayersPanel` spawns stock `QInputDialog` and OS `QColorDialog` → inline `QLineEdit` rename on double-click / `F2` + compact dark studio color swatch popover (with custom color fallback).
  - `InspectorPanel` clips `Clip Metadata` at `1280×720` and prints `24000/1001` → clean vertical budget, `23.98 fps` formatting, and clean `8-bit (yuv420p)` metadata rows.
- **Invariants & Test Contracts:** Preserve all `ToolsPanel` widget aliases (`track_btn`, `matte_quality_combo` `.currentData()` floats `0.42/0.94/2.07`, `refine_matte_btn`, `cancel_track_btn`, `cancel_matte_btn`), `LayersPanel` signals & dict attributes (`name_buttons`, `visibility_buttons`, `lock_buttons`, `swatch_buttons`), `InspectorPanel.edge_settings()` / `set_source_info()`.
- **60-Second Live Dogfood Checklist:**
  1. Resize window to `1280×720` with a clip open — confirm Pipeline, Layers, Edge Finishing, and Clip Metadata all fit cleanly without clipping.
  2. Double-click `Subject 1` in Layers — confirm smooth inline rename (no popup dialog); click color swatch — confirm dark studio palette popover.
  3. Open quality dropdown — confirm `Fast (720p)` / `Balanced (1080p)` / `Full Detail`.

---

### Layer 4: Studio Timeline & Status Bar Polish
- **Files owned (4):** `src/vmt/app/timeline.py`, `src/vmt/app/main_window.py`, `src/vmt/app/controllers/track_controller.py`, `src/vmt/app/controllers/matte_controller.py`.
- **Current Ugly State → Paid-Product Target State:**
  - 28 px `TimelineTrackWidget` with bare unnumbered ticks → 36 px track with crisp timecode/frame ruler labels, subtle hover ghost playhead line, and cleaner In/Out range bracket handles.
  - Individually bordered transport/In/Out/flag/key/mute buttons → borderless ghost transport & nav clusters with clean hairline separators; token-based `active_layer_badge`.
  - Status bar shows `JOBS: idle`, `JOBS: Tracking 45%`, hardcoded `power_label` hex → humanized `Ready`, `Tracking 45%`, `Refining matte 45%`, token-styled `StatusPill` for battery warning, and clean compact progress bar.
- **Invariants & Test Contracts:** Preserve `timeline_bar.slider` alias, `mute_btn.text()` (`"Mute"`/`"Unmute"`), `active_layer_badge`, `readout_label`, `jobs_label`, `cancel_job_btn`, and check any unit test matching `"JOBS:"` strings (update only if intentional, or keep helper consistent).
- **60-Second Live Dogfood Checklist:**
  1. Open a clip and hover across the timeline — confirm numbered ruler ticks, smooth ghost playhead, and tight frame tooltip.
  2. Set In/Out points and scrub — confirm crisp range highlight and zero visual clutter in transport row.
  3. Run a quick track — confirm status bar reads `Tracking …%` (no `JOBS:` prefix) and returns to `Ready`.

---

### Layer 5: Primary Workflow Dialogs (Export, Render Queue, Markers)
- **Files owned (3):** `src/vmt/app/export_dialog.py`, `src/vmt/app/queue_dialog.py`, `src/vmt/app/marker_export_dialog.py`.
- **Current Ugly State → Paid-Product Target State:**
  - `ExportDialog`: cramped unmargined form + hardcoded hex callout colors → clean 2-section layout (`Output Format` + `Range & Destination`), token-only disk space callouts, crisp mono estimate summary bar, and clean footer (`Add to Queue…` | `Cancel` | `Export`).
  - `QueueDialog`: `empty_label` stacked above an empty 6-column table + raw `preset_id` / lowercase `status` / integer `Progress (%)` → `QStackedWidget` swapping between a centered empty state and the styled table; human preset names, semantic `StatusPill`s, and inline progress bars.
  - `MarkerExportDialog`: bare layout, generic `OK`, silent disable on 0 markers → proper dialog margins, `Export Markers…` primary button, singular/plural grammar (`1 marker` / `3 markers`), and friendly empty-state explanation when 0 markers exist.
- **Invariants & Test Contracts:** Preserve `ExportDialog.request` / `try_accept()` / `selected_*()` / `dest_edit` / `export_btn` / `add_to_queue_btn`; `QueueDialog.table` / `refresh()` / button attributes; `MarkerExportDialog.selected_format()` / `selected_markers()` / `marker_count()`.
- **60-Second Live Dogfood Checklist:**
  1. Press `Ctrl+E` — confirm clean sectioned Export dialog with readable estimates and zero hardcoded garish banners.
  2. Open `File → Render Queue` empty — confirm clean centered empty state (no empty table grid underneath); add a job — confirm human preset name and status pill.
  3. Open `File → Export Markers` with 0 markers and with 1+ locked key — confirm helpful empty guidance and `Export Markers…` CTA.

---

### Layer 6: Setup, System & Reference Dialogs
- **Files owned (5):** `src/vmt/app/settings_dialog.py`, `src/vmt/app/model_manager_dialog.py`, `src/vmt/app/first_run_dialog.py`, `src/vmt/app/shortcuts_dialog.py`, `src/vmt/app/about_dialog.py`.
- **Current Ugly State → Paid-Product Target State:**
  - `SettingsDialog`: 3 `QGroupBox`es + dev jargon (`0.42 MP`, `guided edge filter`, `AC`) → flat `SectionDivider` sections, humanized labels (`Fast (720p)`, `Smooth edge transitions`, `AC Power`), token-only muted captions.
  - `ModelManagerDialog`: `QGroupBox` + `edgetam:`/`matanyone_e:` + SHA-256 hex dump + disabled gray `Verified` buttons → clean per-model cards with human titles (`Subject Tracker (EdgeTAM)`), green `Ready` `StatusPill` (button hidden when verified, `Download` primary CTA when missing), and collapsible `Technical Details` for SHA-256/paths.
  - `FirstRunDialog`: `QGroupBox` + `"Continue / Skip for Now"` + generic `film` icon → branded StridIt welcome header, flat storage section, clear `Get Started` primary CTA.
  - `ShortcutsDialog`: raw 3-column `QTableWidget` + blue `Close` button → scrollable grouped shortcut rows with `KeycapBadge` pills, zero-results empty state, and secondary `Close` button.
  - `AboutDialog`: raw monospace legal wall → branded hero header (icon + version + short tagline) + clean tabbed/collapsible `Third-Party Licenses` viewer.
- **Invariants & Test Contracts:** Preserve `SettingsDialog.result_config()` / `result_data_dir()` / widget attributes; `ModelManagerDialog.statuses` / `download_buttons` / `models_folder_label` / `refresh_status()`; `FirstRunDialog.result_config()` / `result_data_dir()`; `ShortcutsDialog.search_edit` / `SHORTCUT_ENTRIES`; `AboutDialog.licenses_view`.
- **60-Second Live Dogfood Checklist:**
  1. Open `File → Settings` — confirm zero `QGroupBox` borders and clean human labels.
  2. Open `Help → Model Weights` — confirm clean model cards with green `Ready` badges (no disabled gray `Verified` buttons, no raw SHA-256 clutter).
  3. Open `Help → Keyboard Shortcuts` and type `"zzz"` — confirm keycap badges and friendly zero-results state.
  4. Open `Help → About` — confirm branded header and tidy license viewer.
