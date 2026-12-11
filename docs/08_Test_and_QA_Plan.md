# 08. Test and QA Plan

## 1. Principles

1. Every requirement in `02` has at least one test below; every test names its requirement.
2. Performance, memory and quality are measured **on the reference PC** (`02` section 5). Results are appended to `12` as new `E-Mnn` entries with the script, arguments, date and raw numbers.
3. Thresholds marked "initial" or "judgment" in this plan are `E-J03` and are calibrated through change requests at M7 (`09`). The measurement scripts in `spikes/` are the baseline harness. After each milestone, rerun `spike_e2e.py` and `spike_media.py`; any stage more than 15% slower than the recorded baseline (E-M04, E-M05) must be explained before the milestone closes (threshold is JUDGMENT).
4. Conditions for performance tests: power adapter connected, high-performance power plan, other GPU programs closed, 3 warm-up runs discarded, report median and p95 of at least 20 samples (or all frames for per-frame timing).

## 2. Tools

| Need | Tool |
|---|---|
| Unit and integration tests | `pytest` |
| Media facts | `ffprobe`, `ffmpeg` (`-f md5` for frame and audio checksums) |
| GPU memory | `torch.cuda.max_memory_allocated()`, NVML (`nvidia-smi --query-gpu=memory.used --format=csv`) |
| RAM and processes | `psutil` |
| Disk watching | a 1 s polling script on the session folder size |
| Small-disk tests | a 300 MB virtual disk (Windows Disk Management, "Create VHD") |
| UI stall detection | a watchdog thread in the UI process that logs gaps over 50 ms |

## 3. Test footage

Stored **outside** the repository. Every clip has a record: id, source URL, licence, resolution, frame rate, purpose, "must track" flag, a stored prompt (points/box on a named frame), and three expected-matte baselines once the first accepted run exists.

| # | Stress case | Source and search (from research E-R06) | Licence |
|---|---|---|---|
| C1 | Flowing hair, busy background | Pexels: `woman hair wind`, `hair blowing slow motion` | Pexels licence (free, no resale of unaltered copies) |
| C2 | Fast motion blur | Pexels: `dancer spinning`, `dance twirl slow motion`; Xiph `stefan` | Pexels; Xiph "freely redistributable" |
| C3 | Occluded then re-appears | Pexels: `walking behind pillar`; Xiph `hall_monitor` | Pexels; Xiph per-clip |
| C4 | Small subject far away | Xiph `bridge_far`; Pexels `wide shot person beach` | Xiph; Pexels |
| C5 | 4K 60 fps phone-style, VFR and rotated | Pexels 4K vertical clip, then make it VFR + rotated with the recipe in `05` section 7 | Pexels |
| C6 | 10-bit / HLG | Shoot 10 s of HLG on a phone (no free log clip found under a clear licence). Xiph Netflix 4K clips: terms unverified, internal testing only (R-17) | Own footage |
| C7 | Glass / smoke / transparent edges | Pexels: `smoke black background`, `pouring wine glass` | Pexels |
| C8 | Two people overlapping | Xiph `FourPeople` (public domain); Pexels `couple dancing` | Public domain; Pexels |
| C9 | The owner's own 1080p person clip (hair, tight crop) used in all spikes | Owner | Owner |
| C10 | The owner's own 4K clip(s) | Owner | Owner |
| C11 | Hard cut between two shots with the subject in both | Join two Pexels clips with FFmpeg `concat` | Pexels |
| C12 | Anamorphic (non-square pixels) | Metadata-only change on any clip with FFmpeg `-vf setsar=...` | Own derivative |
| S1 | Synthetic ramp clip for CI (generated with `ffmpeg -f lavfi -i testsrc2`) | Generated | n/a |

Additional public-domain Xiph clips for A/B runs: `Johnny`, `KristenAndSara`, `vidyo1/3/4` (720p60).

**"Must track" clips** (T-Q01): C1, C2, C8, C9. C3 and C4 are tracked and reported but may legitimately lose the subject until v2 re-entry work (R-10).

## 4. Metrics

| Metric | Definition |
|---|---|
| Per-frame time | Wall clock per stage per frame; median and p95 |
| VRAM peak | `max_memory_allocated` per worker, and NVML total used by all programs |
| IoU | Area of the overlap of two binary masks divided by the area of their union (alpha thresholded at 0.5) |
| Lost-track frame | Mask area equals zero on a frame where the subject is visible |
| Flicker flag | Mask area changes by more than 20% between neighbouring frames (method from research, E-R06) |
| Edge width (10 to 90%) | Distance over which alpha rises from 0.1 to 0.9 across a boundary; used by the owner's checks (E-M06, E-M07) |
| Scrub latency | Time from the input event to the painted proxy frame |
| Fidelity tuple | (frame count, displayed width x height, `r_frame_rate`, duration) of source vs output |

## 5. Test catalogue

"Milestone" is the milestone at which the test must first pass (`09`).

### 5.1 Fidelity

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-F01 | FR-E01, FR-E02, FR-E06, NFR-F1 | For each preset and each clip C1, C5, C9, C10: export a matte; compare the fidelity tuple with the source using `ffprobe -count_frames` | All four values equal (duration within one frame) | M2 |
| T-F02 | FR-M01, FR-M03, FR-E02, NFR-F1 | Open the VFR + rotated clip (`05` section 7); check warnings; export matte; check displayed size and frame count | Warnings shown; displayed size = 720x1280 for the recipe clip; frame count equals decoded source frames. Record Resolve behaviour for P-03 | M2 |
| T-F03 | FR-M03 | Open the 10-bit/HLG clip; export matte | Warning shown; fidelity tuple equal | M2 |
| T-F04 | FR-M04, NFR-F2 | SHA-256 of the whole source file and a directory listing of its folder before and after open, track, export | Identical | M1 |
| T-F05 | FR-M02 | Pick 50 random frame indices; compare the app's full-resolution frame with `ffmpeg -vf "select=eq(n\,i)" -frames:v 1 -f md5 -` | 50 of 50 identical | M1 |
| T-F06 | FR-E03 | Export video with matte (both modes) from a clip with audio; compare codec family, displayed size, frame rate, colour tags; compare audio checksum with `-map 0:a -c copy -f md5` | Video properties equal; audio identical | M2 |
| T-F07 | FR-M05, P-13 | Open: an audio-only file, a file with two video streams, an odd-dimension clip, a clip with non-ASCII characters and a path over 260 characters, a truncated file, a zero-byte file, and the anamorphic clip C12 | Each case ends with a clear message or correct handling, never a crash; odd-dimension output size equals the source; the anamorphic outcome is recorded (settles P-13) | M1 |
| T-F08 | FR-M06 | Set a range a to b on C9; track and export all presets | Output frame count equals b − a + 1; output frame 0 aligns with source frame a | M2 |
| T-F09 | FR-M07 | Open a clip with a non-zero start time (made with `-itsoffset`) and a clip with a timecode tag; export the matte | Matte frame i aligns with source frame i (three frames checked in Resolve); the ProRes matte carries the source timecode | M2 |

### 5.2 Performance

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-P01 | NFR-P1, FR-T01 | Warm tracker; click on 20 different frames of C9; time prompt-sent to mask-received | Maximum ≤ 0.5 s | M3 |
| T-P02 | NFR-P2, FR-T02 | Track 300 frames of C9 at proxy 720p | Median ≥ 5 fps | M3 |
| T-P03 | NFR-P3, FR-M02 | Drag the slider across 1000 frames of C9 and C10 | p95 ≤ 33 ms | M1 |
| T-P04 | NFR-P4, FR-F01 | Final quality on 300 frames of C9 | ≤ 0.65 s/frame end-to-end | M5 |
| T-P05 | NFR-P5 | Final quality on 4K clips (`C10`, `C2`) at 0.42 MP crop | ≤ 0.65 s/frame (`CR-06`, `P-09`) | M5, M7 |
| T-P06 | FR-F05 | Final preview of 24 frames from the current frame of C9, models not yet loaded | Completes within 40 s (initial, judgment) and shows a matte for every frame | M5 |

### 5.3 Resources

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-R01 | NFR-M1, FR-F03 | Run Draft and Final on C9 and C10 sampling NVML every 0.5 s | App VRAM ≤ 3.2 GB; tracker ≤ 1.0 GB; matting ≤ 1.5 GB | M3, M5 |
| T-R02 | NFR-M1, FR-F03 | Test hook asks the worker to allocate beyond the cap | Out-of-memory error within 1 s; no silent slowdown (frame time stays within 2x of baseline) | M3 |
| T-R03 | NFR-M3 | Open, track 100 frames, close; repeat 3 times | RAM and VRAM at the end within 100 MB of the start | M3 |
| T-R04 | NFR-M2 | Track a 1800-frame 1080p clip in 300-frame segments; sample RAM; also record RAM per frame of a 300-frame segment | Peak RAM ≤ 10 GB; per-frame RAM recorded to confirm or correct the 12.6 MB estimate and set P-10 | M3 |
| T-R05 | NFR-R2 | A script opens C9, tracks 50 frames and closes, repeatedly for 2 hours | No crash; RAM growth ≤ 500 MB; VRAM back to baseline | M7 |

### 5.4 Disk

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-D01 | FR-S01, FR-Y04, NFR-D2 | Open, track, export, close, exit normally | `sessions\` empty; workspace holds only config, models, logs | M0 |
| T-D02 | FR-S02, FR-E05, NFR-D2, NFR-F3 | Kill the app (`taskkill /F`) during tracking, and again during export; relaunch | Orphan sessions removed; the `.partial` export file removed (path recorded in the session manifest); no file at the final export path | M0 (stub), M2 |
| T-D03 | FR-E05, NFR-F3 | Export to a nearly full small virtual disk | Clean failure message; `.partial` deleted | M2 |
| T-D04 | NFR-D1 | Watch the session folder during a 1-minute 4K Final job | Peak ≤ 500 MB | M5 |
| T-D05 | FR-E04 | Choose an export larger than free space minus 1 GB (small virtual disk) | Export blocked with the message in `07` | M2 |
| T-D06 | FR-Y05, NFR-D3 | Generate 20 MB of log lines | At most 3 files of 5 MB | M0 |
| T-D07 | FR-E07 | Export twice to the same destination; export when a same-name file exists | Default name `<source>_matte_<preset>`; the second export asks before touching anything; nothing is overwritten silently | M2 |
| T-D08 | P-12, NFR-F3 | Kill the export/app at about 50% of a Final export; relaunch / sweep | `.partial` deleted, no file at final path, and clean re-export matches frame count/size with IoU ≥ 0.98 (`CR-05`) | M5, M7 |

### 5.5 Quality

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-Q01 | NFR-Q1, FR-T04 | Draft tracking on the "must track" clips with stored prompts | 0 lost-track frames | M3 |
| T-Q02 | NFR-Q2 | Flicker flags on all clips, Draft and Final | ≤ 2% of frames on single-subject must-track clips (`C1`, `C2`, `C9`); report-only on overlap/cut/dropout clips (`CR-07`) | M7 |
| T-Q03 | NFR-Q3 | Compare matte on 3 stored frames per clip with the accepted baseline | IoU ≥ 0.98 (`CR-07`) | M7 |
| T-Q04 | P-05, FR-F02 | Final on a clip needing ≥ 2 chunks; compare alpha difference at chunk boundaries with neighbouring frames | No visible pop; boundary difference not above 1.5x the median neighbouring-frame difference (initial threshold) | M5 |
| T-Q05 | FR-F04 | On C1 and C9 compare plain upscale vs edge filter, standard vs High detail, at 100% and 200% | Owner sign-off; results recorded as E-Mnn | M5 |
| T-Q06 | FR-C01, FR-C04 | Add clicks on frame f; re-propagate | Masks outside the affected span byte-identical; locked frames unchanged | M4 |

### 5.6 Compatibility

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-C01 | NFR-C2, FR-E01, P-04 | Import the default matte (ProRes 422 HQ gray) and the PNG sequence into DaVinci Resolve; use each as an external matte on the Color page; check three frames for alignment and the waveform for levels | Black = 0 and white = 1 within 2 of 1023; frames aligned. Otherwise fix range tagging or change the default via CR | PB, M2 |
| T-C02 | FR-E01 | Import ProRes 4444 with alpha; check the alpha in Resolve | Result recorded (usable / awkward) | PB, M2 |

### 5.7 Install and system

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-I01 | FR-Y07, NFR-I1 | Portable `onedir` (`P-11`, `CR-08`) or installer: extract/install, run, remove; list folder, `%LOCALAPPDATA%\VMT`, and `HKCU\Software\VMT` | Nothing left (models only if kept by choice) | M6, M7 |
| T-I02 | FR-Y01 | First-run download; cut the network halfway and resume; corrupt a file | Resume works; SHA-256 mismatch triggers re-download | M6 |
| T-I03 | FR-Y01, FR-Y06, NFR-S1 | Disable the network; use all features; monitor connections during use | Everything works offline; no outbound connection except during the model download | M6 |
| T-I04 | FR-Y03, NFR-L1 | Check shipped licence files and the About list against `11` | Every component listed with its licence text | M6 |
| T-I05 | FR-Y02, FR-Y11, NFR-C1 | Disable the GPU in Device Manager; start the app; read the driver check (P-15) | AI features disabled with the message in `07`; a driver below the minimum gives the driver message | M3 |
| T-I06 | FR-Y10 | On the hybrid-graphics reference PC run Draft and Final; list GPU processes with NVML | Workers run on the NVIDIA GPU; the UI shows the GPU name in use | M3 |
| T-I07 | P-16, R-24 | Build a one-folder frozen test program that loads PyTorch, EdgeTAM (with its Hydra configuration) and MatAnyone 2, tracks 5 frames and mattes 5 frames on the GPU | Runs with no Python on the PATH; folder size recorded | PB |

### 5.8 UI

| ID | Req | Procedure | Pass | M |
|---|---|---|---|---|
| T-U01 | NFR-P6, FR-T03, FR-F02 | Run Final while dragging the slider and zooming; watchdog logs UI stalls | No stall over 100 ms | M5 |
| T-U02 | NFR-P7, FR-T03, FR-F02 | Cancel a tracking job and a Final job 10 times each | Tracker ≤ 1 s, matting ≤ 2 s | M3, M5 |
| T-U03 | FR-C02, FR-C03 | Make 50 brush strokes, undo all, redo all | Mask hash after undo equals the original; after redo equals the edited | M4 |
| T-U04 | NFR-R1 | Kill each worker process during a job | Error shown within 2 s; UI alive; restart works | M3 |
| T-U05 | FR-S03 | Save and reload a project; move the video and relink | Prompts and locked keys identical; file under 1 MB for typical use | M4 |
| T-U06 | FR-Y08 | Set the Windows sleep timeout to 1 minute; run a 10-minute job | The PC stays awake during the job; normal sleep returns afterwards | M0 |
| T-U07 | FR-Y09 | Run at 100%, 125%, 150% and 200% scaling, and across two monitors with different scaling | Text and controls legible; viewer pixel-exact at 100% | M1 |
| T-U08 | FR-Y12 | Press "Copy diagnostics" | Contains app, driver, PyTorch and FFmpeg versions, GPU, settings and the last 200 log lines; no media paths unless the user opts in | M6 |

## 6. Defect severity and exit criteria

| Severity | Definition | Rule |
|---|---|---|
| Blocker | Violates a "Must" requirement, loses or corrupts data, leaves files behind, or modifies the source | Must be fixed before the milestone closes |
| Major | Wrong or unusable behaviour with a workaround | Fix before release, or list in release notes with the owner's agreement |
| Minor | Cosmetic or rare | Backlog |

**Milestone exit:** all tests assigned to the milestone pass; results are recorded in `12`; no Blocker open.
**v1 release:** all tests above pass on the reference PC, `10` has no open High risk without a recorded mitigation, and the About screen and licence files match `11`.

## 7. User-story acceptance

A story in `01` is accepted when every test listed for it passes.

| Story | Tests |
|---|---|
| US-01 open and inspect | T-F02, T-F03 |
| US-02 smooth scrubbing | T-P03, T-F05 |
| US-03 instant mask on click | T-P01 |
| US-04 track with live preview and cancel | T-P02, T-U01, T-U02 |
| US-05 fix a bad frame | T-Q06 |
| US-06 brush and undo | T-U03 |
| US-07 Final quality in the background | T-P04, T-U01, T-Q05 |
| US-08 matte works in DaVinci Resolve | T-F01, T-C01 |
| US-09 video with the cut-out applied | T-F06 |
| US-10 disk-space protection | T-D05, T-D03 |
| US-11 nothing left behind | T-D01, T-D02 |
| US-12 install once, run offline | T-I02, T-I03 |
| US-13 clean removal | T-I01 |
