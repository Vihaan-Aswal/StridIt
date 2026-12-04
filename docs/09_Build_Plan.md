# 09. Build Plan (v2, work-package level)

Supersedes the 8-milestone plan (change record: CR-01 in `12`). This plan says **what** must exist, in **what order**, and **what should work** when each item is done. It does not say how to build it.

## 1. Is 8 milestones enough? No. The skepticism was right.

| Reason | Evidence |
|---|---|
| The 8 milestones were release gates, not units of work. Each hid 6 to 13 separate pieces of work. This plan lists **104 work packages** under the same gates | Count in section 3 |
| When I re-asked "what is missing?", I found at least **ten requirements** the first plan and the requirements document did not contain (range selection, timing alignment, sleep prevention, high-DPI, hybrid graphics, driver check, diagnostics, overwrite protection, Final preview, soak testing) | CR-01, E-J06 |
| Several risky unknowns (frozen app, tracker memory growth, Resolve behaviour, Qt viewer speed) would have been discovered late, after code depended on them | R-24, R-19, R-20, R-03 |
| Plans of this kind usually keep growing after work starts | JUDGMENT (E-J06); no project-specific data |

**This plan is still not complete** (section 7 lists what I probably still miss). Treat it as the best current list, and re-plan at every gate (section 8).

## 2. How the plan is organised

- **Gate** = a stage with a closing test list. A gate closes only when all its tests pass and results are recorded in `12`. Gates: **PB** (pre-build de-risking and decisions), **M0** to **M5**, **M6** (split into M6-A product completeness and M6-B packaging), **M7**.
- **Work package (WP)** = one deliverable. ID = gate + number (for example `M3-05`).
- **Needs** = WPs that must be finished first. A WP may start when its needs are done.
- **Should work when done** = the acceptance goal in plain words. The formal tests are in `08`.
- **Decide / figure out** = open questions the WP must settle; IDs `P-nn` are in `12` section 6.
- Sizes are deliberately absent: I have no measured velocity for this project. After PB, record actual time per WP and use it to estimate the rest.

## 3. Sequence overview

| Gate | Purpose | WPs | Closing tests |
|---|---|---|---|
| **PB** | De-risk the unknowns and take the early decisions before code depends on them | PB-01 to PB-13 (13) | T-C01, T-C02, T-I07 plus recorded measurements |
| **M0** | Platform skeleton: processes, protocol, workspace, hardware, jobs | M0-01 to M0-13 (13) | T-D01, T-D02 (stub), T-D06, T-U06 |
| **M1** | Media core and viewer | M1-01 to M1-12 (12) | T-F04, T-F05, T-F07, T-P03, T-U07 |
| **M2** | Streaming exporter and editor compatibility | M2-01 to M2-13 (13) | T-F01, T-F02, T-F03, T-F06, T-F08, T-F09, T-D02, T-D03, T-D05, T-D07, T-C01, T-C02 |
| **M3** | Tracker | M3-01 to M3-11 (11) | T-P01, T-P02, T-R01 (tracker), T-R02, T-R03, T-R04, T-Q01, T-U02 (tracker), T-U04, T-I05, T-I06 |
| **M4** | Correction tools and project file | M4-01 to M4-07 (7) | T-Q06, T-U03, T-U05 |
| **M5** | Final quality (matting) | M5-01 to M5-13 (13) | T-P04, T-P05, T-P06, T-R01 (matting), T-D04, T-D08, T-Q04, T-Q05, T-U01, T-U02 (matting) |
| **M6-A** | Product completeness | M6A-01 to M6A-09 (9) | T-U08 |
| **M6-B** | Packaging and release candidate | M6B-01 to M6B-07 (7) | T-I01, T-I02, T-I03, T-I04 |
| **M7** | Hardening and regression | M7-01 to M7-06 (6) | T-Q02, T-Q03, T-R05 |

Critical path: PB → M0 → M1 → M3 → M5 → M6 → M7. M2 can run beside M3 once M1 is done. M4 follows M3. Collecting footage (PB-04) continues through every gate.

## 4. Work packages

### PB. Pre-build: de-risk and decide

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| PB-01 | Repository, version control, commit conventions, simple task list, changelog | none | A fresh clone plus the lock file recreates the project | none |
| PB-02 | Reproducible environment: lock file, setup script, pinned versions and git commits (P-07) | PB-01 | On a clean virtual environment the four `spikes/` scripts reproduce E-M01 to E-M05 within 15% | Python version to standardise on |
| PB-03 | Re-run and record the baselines under the lock | PB-02 | New E-M entries exist for all four spikes | none |
| PB-04 | Collect test footage C1 to C12 and S1; record licences and prompts | none | Every clip has a record (`08` section 3); at least C1, C2, C8, C9, C10 present | Which clips you shoot yourself (C6 HLG) |
| PB-05 | Working name VMT adopted and identifiers isolated in one module; final name deferred by the owner (P-17) | none | The working name is used everywhere through that one module | Final name before M6B-02; name conflicts (a sanity search, not legal advice) |
| PB-06 | Minimum NVIDIA driver for CUDA 12.6 (P-15) | none | A documented minimum with the NVIDIA release-notes URL | none |
| PB-07 | Frozen-app smoke test (T-I07, P-16, R-24) | PB-02 | A frozen folder runs a 5-frame track and a 5-frame matte on the GPU with no Python on the PATH; size recorded | How Hydra configuration and package data get included; process start when frozen |
| PB-08 | Qt viewer latency prototype with synthetic 720p frames, `QImage` vs `QOpenGLWidget` (P-06, R-03) | PB-02 | p95 paint latency measured at 100% and 200% scaling; first evidence for NFR-P3 | none |
| PB-09 | Tracker memory growth at 100, 200 and 300 frames (P-10, R-19) | PB-02 | RAM and VRAM per frame recorded; provisional segment length chosen | Does the 12.6 MB per frame estimate hold |
| PB-10 | Resolve import test with FFmpeg-made mattes (T-C01, T-C02, P-04) | PB-04 | Default preset confirmed or replaced; levels result recorded | Range tagging; usability of embedded alpha |
| PB-11 | Resolve timing test: VFR, rotation, start offset, timecode (P-03) | PB-04 | Behaviour recorded; VFR policy chosen or narrowed | Does Resolve conform VFR by frame order |
| PB-12 | Hybrid-graphics check: which GPU PyTorch, NVENC and the UI use (R-25) | PB-02 | NVML shows the process on the NVIDIA GPU; any Windows graphics setting needed is documented | none |
| PB-13 | Input-diversity sample set: odd size, two video streams, audio-only, anamorphic, start offset, corrupt file (R-27) | PB-01 | Files exist, listed with the expected behaviour | none |

### M0. Platform skeleton

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M0-01 | Package layout, module boundaries, import rules; the app name and every identifier (data folder, executables, installer names) defined in one module only (P-17 deferred) | PB-02 | A check fails if the UI imports a model library; changing the name in one place renames every identifier | none |
| M0-02 | Configuration system with defaults and validation (`04` section 7) | M0-01 | Bad values are rejected with a message; defaults load | Which settings need a restart |
| M0-03 | Logging: rotation, levels, no media data | M0-01 | 20 MB of logs leaves at most 3 files of 5 MB (T-D06) | none |
| M0-04 | Message protocol library: framing, envelope, versioning, errors | M0-01 | Round-trip, oversize and unknown-message tests pass | none |
| M0-05 | Worker harness: spawn, handshake, heartbeat, shutdown on closed pipe, role switch; echo worker. Build and test this skeleton before any feature work (R-23) | M0-04 | A killed echo worker is detected within 2 s; closing the UI leaves no workers | Windows process-start and handle-inheritance details |
| M0-06 | Shared-memory transport with acknowledgements and back-pressure | M0-05 | 1000 frames pass with no leaked blocks | Block size classes |
| M0-07 | Supervisor: lifecycle, restarts, crash-to-error events, one GPU worker at a time | M0-05 | A crash becomes a user-visible error; two GPU workers can never run together | Restart limits |
| M0-08 | Workspace manager: session create, exclusive lock, delete on close, orphan sweep, `partials` manifest | M0-02 | T-D01 passes; T-D02 passes with a stub export file | Lock mechanism on Windows |
| M0-09 | Hardware probe: GPUs, VRAM, driver, free disk, power source, hybrid-graphics selection (FR-Y10, FR-Y11) | M0-02 | The report shows the NVIDIA GPU and its VRAM on the reference PC | How workers are pinned to the NVIDIA GPU |
| M0-10 | Error model: exception types, error codes, user-message catalogue | M0-04 | Every code maps to one message; unknown errors map to `E_INTERNAL` | none |
| M0-11 | Application shell: main window, lifecycle, settings persistence, high-DPI setup | M0-02 | Window opens and closes cleanly; settings survive a restart | One instance or several; dark theme |
| M0-12 | Job system: queue, states, progress, cancel, sleep prevention (FR-Y08) | M0-07 | A dummy 10-minute job keeps the PC awake with a 1-minute sleep timeout (T-U06) | Jobs are not persisted across restarts in v1 (confirm) |
| M0-13 | Test harness: pytest layout, synthetic media generator, kill hooks, UI-stall watchdog | M0-01 | `pytest` runs; a worker-kill test and a stall-watchdog test exist | none |

### M1. Media core and viewer

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M1-01 | Source analysis and input compatibility policy (FR-M05, R-27) | M0-05, PB-13 | Every bad input in PB-13 gives a clear message and no crash (T-F07) | Anamorphic policy (P-13) |
| M1-02 | Timing model: frame index, start offset, edit list, timecode (FR-M07) | M1-01 | Frame count and mapping agree with FFmpeg for every PB-13 sample | How edit lists are interpreted |
| M1-03 | Decode service and library choice (P-02) | M1-01 | A comparison of PyAV and the FFmpeg command line (seek accuracy, latency) is recorded and one is chosen | Threading; hardware-decode fallback by benchmark |
| M1-04 | Frame-accurate seek and full-resolution frame service | M1-03 | 50 of 50 random frames match the reference (T-F05) | none |
| M1-05 | Proxy generation and cache (P-01) | M1-03 | Scrubbing meets NFR-P3 within NFR-D1 on C9 and C10 | RAM cache or short-lived file; codec; size limits |
| M1-06 | Frame-cache memory governor | M1-05 | The cache never exceeds its budget in a 1-hour scrub session | Eviction rule |
| M1-07 | Playback engine: play, pause, pacing at source rate, dropping policy, loop | M1-05 | Plays 720p at the source rate without drift for 60 s | Audio playback is out of scope in v1 (confirm) |
| M1-08 | Viewer: rendering path (P-06), zoom, pan, pixel grid, overlay, display modes (fill, outline, matte, green, checkerboard) | M1-05, PB-08 | At 100% the viewer shows exact pixels; modes switch instantly | Preview handling of HDR and log footage (approximate or tone-mapped) |
| M1-09 | Timeline: slider, mask-state strip, prompt markers, In/Out markers, jump to next key | M1-08 | Dragging follows the hand; markers draw; In/Out are stored (FR-M06) | none |
| M1-10 | Open and close flow, recent files, source-untouched guard (FR-M04) | M1-01 | Hash and folder listing of the source are unchanged (T-F04) | Recent-files list stores paths: acceptable? |
| M1-11 | High-DPI and multi-monitor correctness (FR-Y09) | M1-08 | Legible at 100/125/150/200% and across mixed-scaling monitors (T-U07) | Per-monitor scaling behaviour |
| M1-12 | Media warnings and info panel (VFR, rotation, HDR, colour tags) | M1-01 | Warnings appear on the recipe clip from `05` section 7 | none |

### M2. Export core and editor compatibility

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M2-01 | Preset catalogue and size/time estimator | M1-01 | Estimates are within 30% of measured values for the five presets on C9 | Estimation model per preset |
| M2-02 | Export worker core: raw gray frames to FFmpeg, ProRes 422 HQ gray, atomic `.partial` then rename | M0-07, M1-02 | A matte made from synthetic frames passes the fidelity tuple | Safe construction of FFmpeg arguments |
| M2-03 | Remaining matte presets: PNG sequence (folder rename), ProRes 4444 alpha, FFV1, x264 preview | M2-02 | All five presets pass T-F01 and T-F03 on their clips | none |
| M2-04 | Fidelity verifier (frames, displayed size, rate, duration) as a reusable tool | M2-02 | The tool flags a deliberately wrong file | none |
| M2-05 | Timing carry-over: timecode, start offset, rotation display size (FR-M07) | M1-02, M2-02 | Matte aligns with the source frame for frame; ProRes carries the timecode (T-F09) | Which presets can carry timecode |
| M2-06 | Output naming, overwrite protection, destination validation (FR-E07) | M2-02 | Second export asks first; read-only or network destinations fail clearly (T-D07) | Default destination folder |
| M2-07 | Free-space preflight, live monitoring, disk-full handling | M2-02 | Oversize exports are blocked; a full disk fails cleanly (T-D05, T-D03) | none |
| M2-08 | Range export (FR-M06) | M1-09, M2-02 | Output frame count equals the range length (T-F08) | none |
| M2-09 | VFR policy implementation (P-03) | PB-11, M2-02 | Behaviour matches the policy written in `05`; T-F02 passes | Policy choice from the Resolve evidence |
| M2-10 | Video-with-matte modes: composite colour, ProRes 4444 alpha video, audio copy, colour-tag copy, NVENC detection, x264 fallback | M2-02 | Video properties equal the source and the audio is identical (T-F06) | Background colour options; clips with no audio or several tracks |
| M2-11 | Export progress, cancel, cleanup | M0-12, M2-02 | Cancel removes the partial output within 2 s | none |
| M2-12 | Resolve re-verification with real exports | M2-03 | Matte works as an external matte; levels correct (T-C01, T-C02) | none |
| M2-13 | Kill-during-export recovery with real exports | M0-08, M2-02 | Relaunch removes the recorded partial file (T-D02) | none |

### M3. Tracker

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M3-01 | Tracker worker: load, warm session, unload, model and configuration resolution | M0-07, PB-07 | A warm click returns a mask in 0.5 s or less | Checkpoint location |
| M3-02 | VRAM guard: pre-load check, memory cap, error mapping | M3-01 | Exceeding the cap raises an error, not a slowdown (T-R02) | Does the cap count cached memory |
| M3-03 | Segment manager and hand-off (P-10) | M3-01, PB-09 | An 1800-frame clip tracks within the RAM budget (T-R04) | Hand-off quality; overlap between segments |
| M3-04 | Prompt handling: points, box, reset, several prompts | M3-01 | A prompt on any frame gives a mask; reset clears state | Coordinate mapping at any zoom |
| M3-05 | Propagation: forward, backward, both, range, cancel, progress, streamed masks | M3-03 | Tracking meets 5 fps; cancel works within 1 s (T-P02) | How forward and backward results merge |
| M3-06 | Mask store: chunk files, key flags, integrity, cache key | M0-08 | Masks survive close and reopen with "keep session"; a corrupt chunk is detected | Default chunk size |
| M3-07 | Live preview and mask-state strip | M1-09, M3-05 | Masks appear as frames finish; no UI stall over 100 ms | none |
| M3-08 | Scene-cut handling (P-14) | M3-05 | Clip C11 behaves as decided and the behaviour is documented | Detect and warn, split, or nothing |
| M3-09 | No-GPU, low-VRAM, old-driver and wrong-GPU behaviours (FR-Y02, FR-Y10, FR-Y11) | M0-09 | Each case shows its message and disables AI features correctly (T-I05, T-I06) | none |
| M3-10 | Tracker verification: speed, VRAM, leaks, RAM, lost-track, cancel, worker kill | M3-05 | T-P01, T-P02, T-R01 (tracker), T-R03, T-R04, T-Q01, T-U02, T-U04 pass | Thresholds that fail on real clips go through a CR |
| M3-11 | Tracking UX: Track buttons, progress, cancel, error display | M3-05 | A user can track, cancel and see errors without any console | none |

### M4. Correction tools and project file

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M4-01 | Mask edit model: AI keys vs locked keys, storage of edits | M3-06 | Propagation never overwrites a locked frame | Edit storage format and memory use |
| M4-02 | Click correction with span-limited re-propagation | M3-05, M4-01 | Corrections change only the affected span (T-Q06) | Span end rule |
| M4-03 | Brush, eraser, feather, cursor | M4-01, M1-08 | Strokes appear without lag; size and hardness adjustable | Stroke rasterisation resolution |
| M4-04 | Undo and redo, at least 50 steps, memory cap | M4-03 | Undo restores the exact mask (T-U03) | What counts as one step |
| M4-05 | Frame and range operations: clear, copy from neighbour, fill gaps | M4-01 | Operations are undoable and touch only the chosen range | Which operations are essential |
| M4-06 | Project file: save, load, relink, versioning, autosave | M4-01 | Round trip and relink work; autosave restores after a kill (T-U05) | Autosave interval; format migration |
| M4-07 | Shortcuts, tool state, next/previous key navigation | M4-03 | Every shortcut in `07` works; a cheat sheet opens | Conflicts with Windows shortcuts |

### M5. Final quality (matting)

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M5-01 | Crop planner: union box, margin, budget, clamp, waste | M3-06 | Crop size and scale match the formulas in `06` section 4 | Behaviour when the subject touches the frame edge |
| M5-02 | Chunk planner and re-seed policy (P-05) | M5-01 | Chunks follow the waste rule; boundary policy documented | Chunk length and overlap |
| M5-03 | Matting worker and the `Matter` interface (file-based chunks) | M0-07, PB-07 | A 48-frame chunk returns alpha frames; a dummy matter can be swapped in | Alpha file discovery |
| M5-04 | Crop frame writer in the media worker | M1-04 | Crop frames are written at the planned size with no gaps | JPEG or PNG for crop inputs |
| M5-05 | Post-processing: upscale, paste into full frame, seam feathering, optional edge filter (D-08) | M5-03 | The full-frame matte is black outside the crop with no visible seam | Seam feather width |
| M5-06 | Pipeline orchestration: bounded queues, back-pressure, stage timing, unload tracker before matting | M5-03, M5-05, M2-02 | Stages overlap, the GPU paces the pipeline, VRAM stays under the cap | Queue sizes |
| M5-07 | Final preview on a short range (FR-F05) | M5-06 | A 24-frame preview finishes within 40 s (T-P06) | Where preview results live (not stored) |
| M5-08 | Interruption policy and multi-output pass (P-12) | M5-06 | A killed Final export ends as the policy says (T-D08) | Resume or restart; several presets in one pass |
| M5-09 | ETA model and job UI | M5-06 | ETA within 25% after the first minute | Use live seconds per frame |
| M5-10 | Power and thermal awareness: battery warning, slowdown detection | M5-06 | A battery warning appears; slowdown shows in the job panel | Thresholds (R-12) |
| M5-11 | 4K measurement and High detail gating (P-09, R-01) | M5-06 | T-P05 recorded; High detail refuses when the guard says no | NFR-P5 target value |
| M5-12 | Quality comparisons and chunk-boundary check | M5-06 | Owner sign-off on T-Q05; no visible pop at boundaries (T-Q04) | Edge filter default |
| M5-13 | Resource verification | M5-06 | T-P04, T-R01 (matting), T-D04, T-U01, T-U02 pass | none |

### M6-A. Product completeness

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M6A-01 | Settings screens: hardware, processing, storage | M0-11 | Every config key in `04` section 7 is reachable or deliberately hidden | none |
| M6A-02 | Model manager and first-run flow: download, resume, verify, delete | M0-02 | An interrupted download resumes; a corrupt file is detected | Hosting URLs and SHA-256 values (P-07) |
| M6A-03 | About screen, licence texts, notice generation | PB-02 | About lists every component in `11` section 2 | Verify licences of the components marked NOT RESEARCHED |
| M6A-04 | Diagnostics: copy diagnostics, log viewer, problem-report text (FR-Y12) | M0-03 | The copied text has the required fields and no media paths unless opted in (T-U08) | none |
| M6A-05 | Message and empty-state review | M0-10 | Every message in `07` section 9 can be triggered and reads correctly | Wording |
| M6A-06 | Accessibility and polish: keyboard-only use, contrast, scaling re-check | M1-11 | Every tool is reachable by keyboard; scaling test passes again | none |
| M6A-07 | User documentation: quick start, shortcuts, troubleshooting, known limits | M6A-05 | A new user completes a first export from the guide alone | Where the guide lives |
| M6A-08 | Performance profiling and tuning pass | M5-13 | The profile shows no unexplained stage; any change goes through a CR | none |
| M6A-09 | Security and robustness review: untrusted media, argument construction, paths, resource limits | M1-01 | Malformed files cannot make FFmpeg run arbitrary commands; limits are applied | none |

### M6-B. Packaging and release candidate

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M6B-01 | Frozen build of the app and the workers | M6A-01, PB-07 | The frozen app runs the full workflow | Hidden imports and data files |
| M6B-02 | Installer and uninstall hook (P-11) | M6B-01 | Install and uninstall leave nothing behind (T-I01) | NSIS or Inno Setup; per-user install; shortcuts; file association |
| M6B-03 | Licence and notice bundling; FFmpeg build choice (P-08); CUDA terms check | M6A-03 | Every licence file ships (T-I04); the choice is recorded | LGPL or GPL build; presets lost with LGPL |
| M6B-04 | First-run download and offline operation in the installed app | M6A-02 | Resume and hash check work; no network use afterwards (T-I02, T-I03) | none |
| M6B-05 | Clean-machine test: a Windows profile or PC without development tools | M6B-02 | The app installs and runs a full job without any developer tools | Second PC or VM (a VM has no GPU) |
| M6B-06 | Windows security behaviour: SmartScreen, antivirus, long paths | M6B-02 | Behaviours are recorded with documented workarounds | Code signing is out of scope in v1 (confirm) |
| M6B-07 | Versioning, release notes, known-limits page, build archive | M6B-02 | A tagged build with notes and archived artifacts exists | Version scheme |

### M7. Hardening and regression

| WP | Work | Needs | Should work when done | Decide / figure out |
|---|---|---|---|---|
| M7-01 | Full footage regression run with stored baselines | M6B-05 | Every clip runs; three baseline frames per clip are stored | none |
| M7-02 | Metric tooling: lost-track, flicker, regression IoU | M7-01 | The tools run unattended and write a report (T-Q02, T-Q03) | Thresholds via CR |
| M7-03 | Soak and leak testing | M6B-05 | The 2-hour soak passes (T-R05) | none |
| M7-04 | Fix pass for Majors; documentation sync | M7-01 | No open Blocker; documents match behaviour | none |
| M7-05 | Release-candidate sign-off and retrospective: update risks, evidence, decisions, this plan | M7-04 | The release criteria in `08` section 6 are met; `10` is reviewed | none |
| M7-06 | v2 backlog from the deferred list and discovered work | M7-05 | An ordered backlog exists | none |

## 5. Continuous activities (every gate)

| Activity | Rule |
|---|---|
| Evidence | Every measurement becomes an `E-Mnn` entry in `12` |
| Documents | Any behaviour change is a CR (`12` section 4); documents change in the same step |
| Risk review | Re-read `10` at each gate; add and close risks |
| Performance regression | Re-run `spikes/` after any dependency, model or pipeline change; more than 15% slower needs an explanation |
| Backups | Repository to a second location; footage, baselines and measurement results backed up separately (data loss was not otherwise planned for) |
| Dependency watch | Check upstream changes in EdgeTAM, MatAnyone 2, PyTorch, PySide6, PyInstaller and FFmpeg before pinning or upgrading |
| Time boxing | If a WP takes more than twice its first estimate, stop and re-plan (JUDGMENT) |
| Footage | Add a clip whenever a bug is found that the set did not cover |

## 6. Decisions, plans and unknowns register

### 6.1 Decisions only you can make

| Decision | When |
|---|---|
| Final app name (P-17); deferred by you | Before M6B-02 |
| Whether the tool will be shared with others (undecided; the option is kept open by `11` section 3.1) | Before M6B-03 |
| Final-job interruption behaviour you want (resume or restart) (P-12) | M5-08 |
| Whether the recent-files list is acceptable (it stores paths) | M1-10 |
| Whether to test on a second PC | M6B-05 |

### 6.2 Technical decisions pending (`12` section 6)

| Gate | Decisions |
|---|---|
| PB | P-03 (measure), P-04, P-06 (evidence), P-07, P-10 (measure), P-15, P-16 |
| M1 | P-01, P-02, P-06, P-13 |
| M2 | P-03 |
| M3 | P-10 (confirm), P-14 |
| M5 | P-05, P-09, P-12 |
| M6 | P-07 (final pins), P-08, P-11, P-17 (before M6B-02) |

### 6.3 Things to figure out by measuring or reading, not deciding

Tracker hand-off quality between segments; whether the 0.42 MP crop is enough at 4K; how Resolve treats the matte levels, VFR and timecode; Qt viewer latency on this laptop; how the frozen app finds its model configuration; whether PyTorch reserved memory is released under the cap; HEVC and 10-bit decode speed; thermal behaviour in a long job; quality on non-human subjects.

### 6.4 Plans and documents that do not exist yet

User guide (M6A-07), release-notes template (M6B-07), backup plan (section 5), threat review (M6A-09), support and troubleshooting page (M6A-07). Not needed in v1 unless you say so: telemetry plan, update plan, localisation plan.

## 7. What I probably still miss (blind spots)

| Area | Why I may be wrong |
|---|---|
| Anything that needs a GPU or Windows | I cannot run your PC; all GPU facts come from your runs |
| Library changes after my knowledge cutoff (June 2026) | EdgeTAM, MatAnyone 2, PySide6, PyInstaller and FFmpeg may have new versions or APIs; verify when pinning (PB-02) |
| UI feel | Brush feel, layout and workflow polish are iterative; this plan can test "works", not "feels right". Expect extra rounds with you |
| Windows integration | Antivirus, file locks, long paths, hybrid graphics, installer behaviour are classic sources of surprise work (R-24 to R-26) |
| Footage variety | Only one H.264 clip type was measured; phone HEVC, 10-bit, log, 60 fps and VFR may expose new work (R-09, R-27) |
| Resolve behaviour | Known only from documentation and search results until PB-10 and PB-11 |
| Model failure modes | Hair, loose clothing, non-human subjects, long occlusions (R-10, R-13) |
| Unknown unknowns | Expect more WPs. A planning allowance of 20 to 40% more work packages is a **judgment** with no project data behind it; replace it with your measured numbers after PB and M0 |

**Left out on purpose (non-goals), in case you disagree:** audio playback, batch queue for many files, multi-subject runs, EXR output, 16-bit alpha, auto-update, localisation, plug-ins or a Resolve add-on, macOS or non-NVIDIA support, cloud features, telemetry.
**Possibly forgotten, decide whether needed:** batch processing of several clips, persistent job history, EDL/XML export, a "render queue" that survives restarts, user-defined presets.

## 8. Re-planning rule

At every gate close: (1) list work discovered during the gate and add it here through a CR; (2) compare real effort with expectations; (3) re-read sections 6 and 7; (4) update `10`; (5) tell the owner what moved and why. A gate does not open until the previous gate's closing tests have passed and been recorded.
