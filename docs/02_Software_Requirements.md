# 02. Software Requirements

## 1. Scope

Requirements for VMT v1 on the reference PC (section 5). "Must" items are required for v1. Each requirement names the test that proves it (tests are defined in `08`). Evidence IDs (`E-...`) point to `12`.

## 2. System context

```
 User ── UI process (PySide6) ──┬── media worker   (decode, proxy, SourceInfo)
                                ├── tracker worker (EdgeTAM, GPU)
                                ├── matting worker (MatAnyone 2, GPU)
                                └── export worker  (FFmpeg encode)
 Disk: %LOCALAPPDATA%\VMT\{models, sessions, logs, config}   Source video: read-only
```

Details in `03`.

## 3. Functional requirements

### 3.1 Media (FR-M)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-M01 | Open a video file supported by the bundled FFmpeg and show: codec, resolution **as displayed**, frame rate, frame count, duration, pixel format, rotation, colour tags, audio streams | Must | T-F02 |
| FR-M02 | Frame-accurate seek and preview playback from a proxy of at most 720p | Must | T-P03, T-F05 |
| FR-M03 | Detect and warn about: variable frame rate, rotation tag, bit depth above 8, HDR/Log transfer, missing colour tags | Must | T-F02, T-F03 |
| FR-M04 | Never write to, rename, or modify the source file or its folder (except the user-chosen export location) | Must | T-F04 |
| FR-M05 | Input compatibility: accept files with at least one video stream; with several, use the first and warn; handle odd dimensions and non-ASCII or very long paths; refuse audio-only, empty, truncated or corrupt files with a clear message and no crash | Must | T-F07 |
| FR-M06 | In/Out range: the user sets a start and an end frame; tracking and export apply to that range only | Should | T-F08 |
| FR-M07 | Timing alignment: matte frame i corresponds to source frame i, including sources with a non-zero start time, an edit list or a timecode; the source timecode is written into ProRes mattes when present | Must | T-F09 |

### 3.2 Prompting and tracking (FR-T)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-T01 | Prompt on any frame with positive and negative point clicks and a rectangle | Must | T-P01 |
| FR-T02 | Track forward, backward, or both, from the prompted frame to a chosen range | Must | T-P02 |
| FR-T03 | Show masks as frames finish; the user can keep working; cancel stops the job | Must | T-U01, T-U02 |
| FR-T04 | One subject per session (v1) | Must | T-Q01 |

### 3.3 Correction (FR-C)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-C01 | Add positive/negative clicks on any frame and re-propagate forward and/or backward from that frame without altering masks outside the affected span | Must | T-Q06 |
| FR-C02 | Brush and eraser with adjustable size and hardness; adjustable feather | Must | T-U03 |
| FR-C03 | Undo and redo for all mask edits, at least 50 steps | Must | T-U03 |
| FR-C04 | Frames edited by the user are locked keys: propagation never overwrites them | Must | T-Q06 |

### 3.4 Quality levels and matting (FR-F)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-F01 | Two quality levels: **Draft** (tracker mask only) and **Final** (tracker + matting). Chosen per export | Must | T-P04 |
| FR-F02 | Final runs as a background job with progress, estimated time and cancel; the UI stays responsive | Must | T-U01, T-U02 |
| FR-F03 | Matting runs on a crop around the subject with a pixel budget of 0.42 MP (default) or 0.94 MP ("High detail", allowed only if the VRAM guard passes). Never on the whole frame | Must | T-R01, T-R02 |
| FR-F04 | Optional edge refinement (guided filter), **off by default** | Should | T-Q05 |
| FR-F05 | Final preview: run Final quality on a short range (default 24 frames) from the current frame, to judge edges before committing to a full job | Should | T-P06 |

### 3.5 Export (FR-E)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-E01 | Matte presets: **ProRes 422 HQ grayscale (default)**, PNG sequence 8-bit, ProRes 4444 with alpha, FFV1 lossless (MKV), x264 preview | Must | T-F01, T-C01, T-C02 |
| FR-E02 | Every preset: frame count equals the source (or the selected range, FR-M06); width and height equal the source **as displayed**; frame rate equals exact rational `r_frame_rate` for CFR or `avg_frame_rate` for VFR (`CR-04`, `P-03`); duration equal within one frame | Must | T-F01, T-F02 |
| FR-E03 | "Video with mask applied": (a) source composited over a solid colour, encoded with the source's codec family, size, frame rate and colour tags, or (b) ProRes 4444 with alpha. Audio copied without re-encoding | Must | T-F06 |
| FR-E04 | Before export, estimate output size; refuse if it exceeds free space minus 1 GB; warn above 80% of free space (R-21) | Must | T-D05 |
| FR-E05 | Atomic export: write `<name>.partial` in the destination folder, rename on success, delete on cancel or failure | Must | T-D02, T-D03 |
| FR-E06 | Export from the same tracked session can be repeated with a different preset without re-tracking (Final quality repeats matting unless P-12 provides a multi-output pass) | Should | T-F01 |
| FR-E07 | Output naming: default name `<source>_matte_<preset>`; never overwrite an existing file or folder without explicit confirmation | Must | T-D07 |

### 3.6 Session and storage (FR-S)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-S01 | Sessions are ephemeral: closing a video deletes its session folder, unless the user enabled "Keep session for resume" | Must | T-D01 |
| FR-S02 | At launch, delete orphaned session folders (owner process not running, or older than 24 hours) | Must | T-D02 |
| FR-S03 | A small project file (JSON) stores the media path and hash, prompts, edits and settings; it never contains media or masks | Should | T-U05 |

### 3.7 System (FR-Y)

| ID | Requirement | Pri | Verified by |
|---|---|---|---|
| FR-Y01 | First run downloads model weights with SHA-256 check and resume; shows sizes; works offline afterwards | Must | T-I02, T-I03 |
| FR-Y02 | Detect GPU name, VRAM and driver; AI features are disabled with a clear message if no NVIDIA GPU with at least 4 GB is found | Must | T-I05 |
| FR-Y03 | About screen lists every third-party component with its licence text; "non-commercial use only" is shown | Must | T-I04 |
| FR-Y04 | Disk panel shows sizes of workspace, models and logs, with a "clean now" action | Should | T-D01 |
| FR-Y05 | Local rotating log, no network logging | Must | T-D06 |
| FR-Y06 | No network access except the model download, started by explicit user action | Must | T-I03 |
| FR-Y07 | Uninstall removes the app and its data; asks whether to delete models | Must | T-I01 |
| FR-Y08 | While any job runs, ask Windows not to sleep; release the request afterwards | Must | T-U06 |
| FR-Y09 | Correct display at 100%, 125%, 150% and 200% scaling and across monitors with different scaling | Must | T-U07 |
| FR-Y10 | On hybrid-graphics laptops, run the AI workers on the NVIDIA GPU and show which GPU is in use | Must | T-I06 |
| FR-Y11 | Check the NVIDIA driver against the minimum for CUDA 12.6 (value PENDING, P-15) and show a clear message when it is too old | Should | T-I05 |
| FR-Y12 | "Copy diagnostics": app, driver, PyTorch and FFmpeg versions, GPU, settings and the last 200 log lines; no media paths unless the user opts in | Should | T-U08 |

## 4. Non-functional requirements (targets)

"Basis" tells you why the number was chosen. A target marked **UNVERIFIED** has no measurement yet and is set by judgment until its test runs.

### 4.1 Performance

| ID | Requirement | Target | Basis | Test |
|---|---|---|---|---|
| NFR-P1 | First mask after a prompt (warm session) | ≤ 0.5 s | Measured 0.02 to 0.4 s, 0.57 s on a cold first run (E-M01, E-M04) | T-P01 |
| NFR-P2 | Tracker speed, native size, FP32 | ≥ 5 fps | Measured 5.6 to 5.9 fps (E-M01, E-M04) | T-P02 |
| NFR-P3 | Scrubbing latency, 720p proxy, p95 | ≤ 33 ms | UNVERIFIED; Qt path avoids the web-view bridge (E-R05, E-J01, R-03) | T-P03 |
| NFR-P4 | Final quality end-to-end, 1080p | ≤ 0.65 s/frame | Measured estimate 0.59 s/frame (E-M04) | T-P04 |
| NFR-P5 | Final quality end-to-end, 4K | ≤ 0.65 s/frame (≥ 1.5 fps) at 0.42 MP crop | Calibrated via `CR-06` (`E-M32` 0.296 s/f matting on `C10`, `E-M37` 0.346 s/f on `C10` & 0.519 s/f on `C2`) | T-P05 |
| NFR-P6 | UI thread blocked at most | 100 ms during any job | UNVERIFIED, judgment (E-J03) | T-U01 |
| NFR-P7 | Cancel takes effect | ≤ 1 s (tracker), ≤ 2 s (matting) | UNVERIFIED, judgment (E-J03) | T-U02 |

### 4.2 Memory

| ID | Requirement | Target | Basis | Test |
|---|---|---|---|---|
| NFR-M1 | GPU memory used by the app, any moment | ≤ 3.2 GB hard cap; tracker ≤ 1.0 GB; matting ≤ 1.5 GB at 0.42 MP | Measured peaks 0.5 GB (24 to 60 frames; longer segments UNVERIFIED, R-19) and 0.7 GB (E-M01, E-M03, E-M04); whole-frame matting spilled to 7 GB and ran 58x slower (E-M03, E-R08) | T-R01, T-R02 |
| NFR-M2 | RAM used by the app during any job | ≤ 10 GB | Research budget (E-R13); 16 GB machine | T-R04 |
| NFR-M3 | After 3 open/close cycles, RAM and VRAM return to baseline | within 100 MB | Research test (E-R13); threshold is judgment (E-J03) | T-R03 |

### 4.3 Disk

| ID | Requirement | Target | Basis | Test |
|---|---|---|---|---|
| NFR-D1 | Session temp data during a job, excluding the export output | ≤ 500 MB | Research budget (E-R13) | T-D04 |
| NFR-D2 | Files left in `sessions\` after normal exit / after a crash and relaunch | 0 / 0 | Owner requirement | T-D01, T-D02 |
| NFR-D3 | Log size | ≤ 3 files of 5 MB | Judgment | T-D06 |

### 4.4 Fidelity and reliability

| ID | Requirement | Target | Basis | Test |
|---|---|---|---|---|
| NFR-F1 | Exported matte vs source | frames equal; size (as displayed) equal; frame rate equal; duration within one frame | Measured: all five presets matched on a 4K clip (E-M05) | T-F01, T-F02 |
| NFR-F2 | Source file unchanged | SHA-256 identical before and after | Owner requirement | T-F04 |
| NFR-F3 | No partial file at the final export path | always | Research (E-R13) | T-D02, T-D03 |
| NFR-R1 | A worker crash shows an error within 2 s, the UI stays alive and the session stays usable | always | Design (E-J02) | T-U04 |
| NFR-R2 | Long-run stability | 2 hours of repeated open, track and close: no crash, RAM growth ≤ 500 MB, VRAM back to baseline | Judgment (E-J03) | T-R05 |

### 4.5 Quality

| ID | Requirement | Target | Basis | Test |
|---|---|---|---|---|
| NFR-Q1 | Lost-track frames (mask area zero) on the baseline clips | 0 on the clips designated "must track" | Research test method (E-R06) | T-Q01 |
| NFR-Q2 | Flicker flags (mask area jumps over 20% between neighbouring frames) | ≤ 2% of frames on single-subject must-track clips (`C1`, `C2`, `C9`); report-only on overlap/cut/dropout clips | Calibrated via `CR-07` (`E-M37`: `C1` 0/0, `C2` 3/0, `C9` 0/0) | T-Q02 |
| NFR-Q3 | Matte regression against stored baselines | IoU ≥ 0.98 on 3 frames per clip | Confirmed via `CR-07` (`E-M37` measured `0.9989–1.0000` across all clips) | T-Q03 |

### 4.6 Compatibility, install and compliance

| ID | Requirement | Target | Basis | Test |
|---|---|---|---|---|
| NFR-C1 | Supported platform | Windows 10/11 x64; NVIDIA GPU with ≥ 4 GB VRAM; driver supporting CUDA 12.6. Tested only on the reference PC | E-M09, E-R02 | T-I05 |
| NFR-C2 | Editor compatibility | Default matte works as an external matte in DaVinci Resolve | PENDING (P-04); E-R11 | T-C01 |
| NFR-I1 | Clean install and uninstall | nothing left in the portable/install folder, `%LOCALAPPDATA%\VMT`, or `HKCU\Software\VMT` (models only if the user chose to keep them) | `CR-08`, `P-11` (`E-M36`, `E-M40`) | T-I01 |
| NFR-L1 | Licence compliance | all licence texts shipped; non-commercial notice shown | E-R04 | T-I04 |
| NFR-S1 | Privacy | no telemetry, no outbound traffic except model download | Owner requirement | T-I03 |

## 5. Reference PC and environment (the only tested configuration)

| Item | Value | Evidence |
|---|---|---|
| CPU / RAM | Intel i5-10300H (4 cores, 8 threads) / 16 GB (15.8 usable) | Owner |
| GPU | NVIDIA GTX 1650 Ti laptop, 4096 MB VRAM, compute capability 7.5, no tensor cores | E-M09 |
| VRAM in use by other programs at idle | about 0.8 GB (earlier measurement 0.25 to 0.32 GB by the research agent) | E-M09 |
| Free disk (C:) | Post-factory-reset (to be re-recorded in `PB-02`/`PB-03`); `D:\` is used for dev downloads and caches (CR-03) | Owner / `CR-03` |
| Software used for all measurements | torch 2.14.1+cu126, CUDA 12.6, cuDNN 9.10.02, FFmpeg n8.1.3-41-ga8029b6528-20261127 | E-M09 |
| Editor | DaVinci Resolve | Owner |

## 6. Constraints

| ID | Constraint | Source |
|---|---|---|
| C-1 | Personal, non-commercial use only | D-01, E-R04 |
| C-2 | Runtime is PyTorch (CUDA 12.6) in v1 | D-02, E-R01 |
| C-3 | One model on the GPU at a time | D-07 |
| C-4 | FP32 precision | D-04 |
| C-5 | The source video is read-only | FR-M04 |
| C-6 | Whole-frame matting is forbidden | D-06 |

## 7. Traceability

User stories US-01 to US-13 in `01` each name the requirements they depend on. Every FR/NFR names its test. Every test in `08` names the requirement it proves. Every milestone in `09` lists the tests that close it. A requirement without a passing test is not done.
