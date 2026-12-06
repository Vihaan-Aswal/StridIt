# 10. Risk Register

Ratings (Likelihood L, Impact I: Low / Medium / High) are **JUDGMENT** unless the evidence column says otherwise. "Detected by" names the test that would show the risk happening. A risk is closed only by a recorded measurement or decision (`12`).

| ID | Risk | L | I | Evidence | Mitigation | Detected by | Owner |
|---|---|---|---|---|---|---|---|
| R-01 | **4K matte quality is unverified.** A large 4K subject is matted at 0.42 MP, about 3x upscale; the edge filter gave almost nothing at 1080p (E-M07), so softness may be visible | M | H | E-M04 (1080p only), E-M06, E-M07 | Measure in M5 (T-P05, T-Q05); offer High detail (0.94 MP) for close-ups; Draft vs Final comparison on C10; later a better refinement method (deferred) | T-Q05, T-P05 | M5 |
| R-02 | GPU memory spills into system RAM silently, making jobs about 58x slower. The research's practical floor for this pipeline is 6 GB with tensor cores; the reference PC is below it, so headroom is small | M | H | E-M03, E-R08, E-R13 | VRAM guard: pre-load check, per-process cap, one GPU worker, never whole-frame matting | T-R01, T-R02 | M3 |
| R-03 | Qt viewer misses 33 ms scrub latency | L | M | None yet (NFR-P3 unverified) | Measure in M1; use `QOpenGLWidget` with GPU texture upload; proxy strategy P-01; last resort: change UI technology via CR | T-P03 | M1 |
| R-04 | MatAnyone licence (non-commercial) blocks sharing or selling | H if the owner ever wants to distribute widely | H | E-R04 | D-01 limits v1 to personal use; matting behind the `Matter` interface so it can be replaced; no paid or ad-supported build | T-I04 | M6 |
| R-05 | Install size about 4.4 GB (about 2 GB installer) | H | M | E-R02 | Accepted trade-off; state it on the download page; no DLL surgery; revisit DirectML or ONNX only in a later version | T-I01 | M6 |
| R-06 | PyInstaller with PyTorch bundles unwanted files or breaks at start | M | M | E-R02 (hooks may pull test/data dirs) | Build one-folder; analyse the folder; measure; kill test from Task Manager | T-I01 | M6 |
| R-07 | A moving subject makes the fixed crop large (crop waste), and re-seeding MatAnyone at chunk boundaries may pop or flicker | M | M | E-M04 (waste 1.37 on one clip; single chunk only) | Chunk rule from crop waste; overlap or cross-fade if needed (P-05); test on C2, C3 | T-Q04, T-Q02 | M5 |
| R-08 | Temporary files left after crash or kill | M | M | Owner requirement | Exclusive session lock, startup sweep, manifest `partials`, atomic writes | T-D01, T-D02 | M0, M2 |
| R-09 | Only H.264 8-bit 4K was measured. HEVC, 10-bit, ProRes and 60 fps sources may decode slowly or behave differently | M | M | E-M05 | Run `spike_media.py` on C5 and C6 at M1; hardware decode fallback chosen by benchmark | T-F02, T-F03, T-P03 | M1 |
| R-10 | Occlusion and re-entry: the tracker loses the subject after long occlusion or with similar objects | H | M | E-R14 (research), E-M02 (divergence on a tiny subject) | Manual correction in v1 (FR-C01); automatic recovery deferred to v2 | T-Q01 (must-track clips), report on C3 | M3, v2 |
| R-11 | Library or driver updates change speed or results (PyTorch, CUDA, packages installed from a git branch) | M | M | E-M09 | Pin versions and commits (P-07); re-run `spikes/` after any change; CR for upgrades | spike reruns (`08` section 1) | M0, M6 |
| R-12 | Laptop thermal throttling slows long jobs | M | L | Not measured | Progress shows live seconds per frame; measure a 10-minute run in M5 | T-P04 (long run) | M5 |
| R-13 | MatAnyone 2 is a human matting model; non-human subjects may matte poorly | M | M | E-R09 | Draft quality always available; test on non-human clip at M5; document | T-Q05 | M5 |
| R-14 | The MatAnyone 2 weights licence is implied, not stated on the model card | L | M | E-R04 | Keep the notice; optional email to the authors; keep the reply | T-I04 | M6 |
| R-15 | At 4K the CPU (ProRes encode 194 to 331 ms/frame plus crop/upscale) may become as slow as the GPU stage | M | M | E-M05 | Measure in M5; offer lighter presets as the fast option; encode in parallel with GPU work | T-P05 | M5 |
| R-16 | NVENC differs by GPU generation or driver | L | L | E-R12; works on the reference GPU (E-M05) | Detect at first use; fall back to libx264 | T-F06 | M2 |
| R-17 | Licence of some test clips is unclear (Netflix 4K clips) | L | L | E-R06 | Use own footage or clear licences; internal testing only | n/a | M7 |
| R-18 | The research library had independent review for only 3 of 38 files | M | M | E-R16 (digest gap audit) | Every research claim that drives a decision is either confirmed by a measurement or labelled; decisions that rest only on research carry a revisit trigger | evidence log review at each milestone | all |
| R-19 | **Tracker RAM and VRAM grow with segment length.** Estimate: 12.6 MB RAM per frame (1024 x 1024 float32), so 1800 frames would need about 22 GB; VRAM peak measured only up to 60 frames | L | M | `E-M13`, `E-M15` (PB-09): ~12.0 MB/f RAM confirmed; `offload_video_to_cpu=True` holds 300f at `885.5 MB` NVML VRAM and `5.13 GB` RAM at `6.13 fps` | Segments of at most 300 frames with `offload_video_to_cpu=True` and mask hand-off (D-20); confirm hand-off quality in M3 (T-R01, T-R04, P-10) | T-R04, T-R01 | M3 |
| R-20 | Resolve's handling of mattes is unverified: brightness range (limited vs full), and VFR sources | L | M | `E-M16`, `E-M17` (PB-10/PB-11, Resolve 21): ProRes 422 HQ gray & PNG sequence hit 0–1023 full range (`Auto`); ProRes 4444 alpha usable; VFR clip read at `avg_frame_rate` (48 fps) vs `r_frame_rate` (60 fps) matte | P-04 settled (ProRes 422 HQ gray default); settle VFR rate rule (P-03, T-F02) in M2 | T-C01, T-F02 | M2 |
| R-21 | Disk space: 4K ProRes 4444+alpha exports are about 2.1 GB per minute (`E-M05`); large exports can exhaust free space on the target drive | L | L | E-M05 | Preflight free-space check (`FR-E04`); lighter default preset (`D-11`); the owner can free space or export to `D:\` | T-D05 | M2 |
| R-22 | MatAnyone 2 is installed from a git branch (`main`) and EdgeTAM from a clone; upstream changes break builds | M | M | E-M09 | Pin commit hashes and weight SHA-256 (P-07); keep a local copy of the exact sources used | M0 check | M0 |
| R-23 | Solo-developer complexity: four processes, shared memory, custom protocol | M | M | E-J02 | Milestone gating; M0 builds and tests the process skeleton first with echo workers; simplest implementation first; no feature work until M0 tests pass | M0 tests | M0 |
| R-24 | Model libraries break when frozen (Hydra configuration lookup, package data files, multiprocessing start on Windows) | L | M | `E-M14` (PB-07, T-I07): `--onedir` `smoke_frozen.exe` passed 5f EdgeTAM + 5f MatAnyone2 on GPU with no Python on `PATH`; `P-16` bundling flags recorded | Reuse `spikes/smoke_frozen.spec` flags (`--paths`, `--collect-data sam2/matanyone2/hydra`, `--collect-binaries torchvision`, `freeze_support()`) in M6B-01 | T-I07 | PB (verified), M6 |
| R-25 | Hybrid graphics: Windows may run workers or NVENC on the Intel GPU, or hide the NVIDIA GPU | L | M | `E-M10` (PB-12): Driver 610.91, PyTorch CUDA 12.6, NVML PID match on GTX 1650 Ti, `h264_nvenc` verified | Select the GPU explicitly, show which one is used, verify with NVML in M3 | T-I06 | M3 |
| R-26 | Long jobs interrupted by Windows sleep, antivirus scans or file locks | M | M | Not measured | Prevent sleep during jobs (FR-Y08); retry file operations (`04` section 5) | T-U06, T-D02 | M0 |
| R-27 | Input diversity (anamorphic pixels, edit lists and start offsets, several streams, odd sizes, corrupt files) breaks fidelity or crashes | M | M | Only one H.264 clip type was measured (E-M05) | Input policy (FR-M05, FR-M07), test files C11, C12 and the PB sample set, P-13 | T-F07, T-F09 | M1, M2 |
| R-28 | **The plan is incomplete.** The first plan missed at least ten requirements (found in the 2 Dec 2026 review) and more work will appear | H | M | E-J06 | Work-package plan with a discovery buffer; re-plan at every gate; log discovered work in `12` section 8 | gate reviews | all |
| R-29 | If the tool is shared, other PCs (other GPUs, drivers, Windows builds, footage) will hit paths that were never tested | M if shared | M | Only the reference PC was measured (E-M09) | State "tested on one configuration" in the release notes; clear hardware and driver messages (FR-Y02, FR-Y11); diagnostics (FR-Y12); no support promise | T-I05, T-U08 | M6-B |

## Top risks to watch (High impact, not yet reduced by evidence)

1. **R-19** tracker memory growth: decides segment length; measured first in M3.
2. **R-01** 4K matte quality: first measured in M5; has fallbacks.
3. **R-04** licence: closed by D-01 as long as the tool stays personal.
4. **R-02** GPU spill: designed out by the guard; proven by T-R02.

## Review rule
At each milestone close: re-read this table, update L/I using new evidence, add risks found, and close those settled by measurement.
