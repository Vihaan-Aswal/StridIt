# 03. Architecture

## 1. Principles (each backed by evidence)

| # | Principle | Why | Evidence |
|---|---|---|---|
| A1 | The GPU is the bottleneck; everything else is pipelined around it | Tracker 0.17 s/frame + matting 0.35 s/frame vs CPU work of 0.08 s | E-M04 |
| A2 | Never ask the GPU for more than 3.2 GB | Windows silently spills to system RAM; one test ran 58x slower | E-M03, E-R08 |
| A3 | One GPU model loaded at a time | Peaks are small (0.5 and 0.7 GB) but cascade headroom is not needed and isolation is cheap | E-M01, E-M03 |
| A4 | Heavy work runs in worker processes, never in the UI process | Crash isolation, freed VRAM on exit, no global-state clashes between model libraries | E-J02, E-R01 |
| A5 | Never hold a whole video in memory; stream in small chunks | A raw 4K frame is about 25 MB | E-R13 |
| A6 | Store small, recompute big: masks at proxy resolution, full resolution only at export | Disk and RAM discipline | E-R13 |
| A7 | Nothing is written outside the workspace and the user's export location | Owner requirement | `02` NFR-D2 |
| A8 | Models and the UI are replaceable behind stable interfaces | Licence and runtime may change (D-01, D-02) | E-R01, E-R04 |

## 2. Process model

```mermaid
flowchart LR
  subgraph UI["UI process (PySide6)"]
    V[Viewer + timeline]
    T[Tools: prompts, brush]
    J[Job panel]
    S[Supervisor]
  end
  S -- JSON messages over pipes --> MW[media worker]
  S --> TW[tracker worker - EdgeTAM, GPU]
  S --> XW[matting worker - MatAnyone 2, GPU]
  S --> EW[export worker - FFmpeg]
  MW -- shared memory frames --> V
  MW -- shared memory frames --> TW
  XW -- shared memory alpha --> EW
  W[(Workspace on disk)]:::d
  S --- W
  classDef d fill:#eee,stroke:#999
```

| Process | Contains | Lifetime | GPU |
|---|---|---|---|
| UI | Qt event loop, viewer, tools, job panel, Supervisor | App run | none |
| media worker | Probe, decode, proxy, frame cache, crop/resize | While a video is open | none |
| tracker worker | EdgeTAM, FP32 | Warm while the user prompts and corrects; stopped before Final starts | yes (about 0.5 GB) |
| matting worker | MatAnyone 2 | Only during a Final job | yes (about 0.7 GB at 0.42 MP) |
| export worker | FFmpeg subprocess, atomic writer | Only during an export | none (CPU encode; NVENC only for video export) |

Workers are the same executable started with a role argument (`vmt-worker <role>`), in development `python -m vmt.workers.<role>`. Frames travel through `multiprocessing.shared_memory` blocks (freed by Windows when the last handle closes: no leftover files); control messages travel over stdin/stdout pipes (`04`). No sockets, no localhost.

## 3. Components

| Component | Responsibility | Spec |
|---|---|---|
| Supervisor | Starts, monitors and stops workers; routes messages; enforces "one GPU worker at a time"; owns the job queue; turns crashes into user messages | `04` |
| Viewer | Shows a proxy frame plus mask overlay; handles zoom, pan, scrub; never decodes video itself | `07` |
| Workspace manager | Creates sessions, lock files, sweeps orphans, deletes on close | `04` section 3 |
| Media worker | `SourceInfo`, frame index, proxy frames, full-resolution crops for matting | `05` |
| Tracker worker | Prompt handling, propagation, binary masks at proxy resolution | `06` |
| Matting planner | Computes crop windows and chunks from tracker masks | `06` |
| Matting worker | Alpha for each chunk at crop resolution | `06` |
| Post-processor | Optional edge filter, upscale alpha to full frame, paste into full-size matte | `06` |
| Export worker | Receives full-size matte frames, encodes through FFmpeg, writes atomically | `05` |
| Model manager | Download, SHA-256 verify, resume, locate weights | `11` |
| Hardware probe | GPU(s), VRAM, driver (minimum version, P-15), free disk, power source; selects the NVIDIA GPU on hybrid-graphics laptops (FR-Y10, R-25) | `06`, `11` |

## 4. Data flows

### 4.1 Open and scrub
1. UI asks the media worker to open a path. Media worker probes (`ffprobe`), builds the frame index, starts proxy generation (strategy pending, P-01), returns `SourceInfo`.
2. The viewer requests frame N. The media worker returns it in a shared-memory block (at most 720p). Latency target: NFR-P3.

### 4.2 Prompt and track (Draft quality)
1. The user clicks. Supervisor ensures the tracker worker is warm (loads EdgeTAM once).
2. Tracker worker receives the proxy frames it needs from the media worker, runs the prompt, returns the mask for the prompted frame (NFR-P1), then propagates and streams one mask per finished frame.
3. Masks are stored in the session as compressed chunks (`04` section 4). The viewer shows them as they arrive.

### 4.3 Correct
New prompts on a frame re-run propagation from that frame only, in the requested direction, stopping at the next locked key or the range end. Brush edits become locked keys.

### 4.4 Final quality export (pipeline)
```
 tracker masks ─► planner (crop windows per chunk)
        ┌──────────────────────────────────────────────────────────────┐
 media: decode full-res chunk ► crop + resize to 0.42 MP ──► (queue ≤3)
 matting worker (GPU): alpha at crop size ──► (queue ≤3)
 post: [optional edge filter] ► upscale to crop size ► paste into full-frame matte ──► (queue ≤3)
 export worker: raw gray frames ► FFmpeg ► .partial ► rename
        └──────────────────────────────────────────────────────────────┘
```
- Before Final starts, the tracker worker is stopped to free VRAM, then the matting worker is started.
- Queues are bounded; a full queue pauses the stage before it. The GPU stage is the pacing stage (A1).
- Chunk start: MatAnyone 2 is re-seeded with the tracker mask of the chunk's first frame (P-05 sets chunk length; R-07 covers the risk).

### 4.5 Cancel
UI sends `cancel`; the Supervisor stops the active worker (cooperative, then kill after the timeout in NFR-P7), deletes the `.partial` file, and leaves tracker masks intact.

## 5. Memory budgets

| Resource | Budget | Where it goes |
|---|---|---|
| VRAM total (hard cap) | 3.2 GB | tracker 0.5 GB measured, matting 0.7 GB measured at 0.42 MP; other programs already use about 0.8 GB (E-M09) |
| RAM | 10 GB | decode ring (3 to 4 frames; 4K frame about 25 MB), proxy cache (about 64 frames at 720p, about 3.7 MB each as RGBA), one matting chunk, three bounded queues, Python and Qt |
| Disk (session) | 500 MB | proxy (P-01) and compressed masks; excludes the export file |

**VRAM guard (design; verified by T-R02):**
1. Before loading any model, read free VRAM (`torch.cuda.mem_get_info`); refuse with a message if free memory is below the model need plus 500 MB.
2. After loading, set the process memory fraction so PyTorch raises an out-of-memory error at the cap instead of spilling into shared memory. The cap applies to memory PyTorch has *reserved* (allocator cache included), which was larger than the memory in use in the 0.94 MP test (3.6 GB reserved vs 1.7 GB allocated, E-M03), so T-R02 must confirm that PyTorch frees cached blocks and retries before it reports an error.
3. A request for the 0.94 MP matting mode is rejected unless the guard has room for it (measured: 1.7 GB allocated but the GPU was full, E-M03).
4. Only one GPU worker exists at a time (A3).

## 6. Scheduling rules

1. One GPU job at a time. Prompting (tracker) preempts nothing; Final cannot start while the tracker is mid-propagation (UI offers "wait" or "cancel tracking").
2. CPU stages (decode, post-process, encode) may run concurrently with the GPU stage.
3. The UI thread never waits on a worker; all calls are asynchronous (NFR-P6).
4. Thermal behaviour is unmeasured (R-12); long jobs report speed so a slowdown is visible.
5. At 4K, CPU work per frame (ProRes 422 HQ encode 194 ms, plus crop, upscale and paste) approaches the GPU time of about 0.52 s on 4 cores (E-M05, R-15). Measure in M5 (T-P05) and, if the encoder becomes the bottleneck, offer the lighter presets (PNG sequence, FFV1) as the fast option.
6. While any job runs the Supervisor asks Windows not to sleep and releases the request afterwards (FR-Y08, R-26).

## 7. Failure handling

| Failure | Detection | Behaviour |
|---|---|---|
| Worker crashes | Pipe closed / exit code | UI shows error in ≤ 2 s; session stays; the worker restarts on next use (NFR-R1) |
| GPU out of memory | OOM exception at cap | Job stops cleanly; message suggests closing other GPU programs; `.partial` deleted |
| GPU driver reset | CUDA error | Same as crash; worker restart |
| Disk full during export | Write error | Job stops; `.partial` deleted; message (T-D03) |
| FFmpeg error | Non-zero exit | Last 20 error lines shown; `.partial` deleted |
| Model file missing or corrupt | SHA-256 mismatch | Re-download offered; AI features disabled until fixed |
| App killed or power loss | Stale lock on next launch | Orphan sweep removes the session folder and the export `.partial` paths recorded in its manifest (FR-S02, T-D02) |
| Source file moved | Open error on access | Project file offers relink by hash |

## 8. Technology choices

| Area | Choice | Decision | Status |
|---|---|---|---|
| UI | PySide6 (Qt 6, LGPL) | D-12 | Accepted |
| Inter-process control | JSON messages over stdin/stdout pipes | D-14 | Accepted |
| Frame transfer | `multiprocessing.shared_memory` | D-14 | Accepted |
| Decode library | PyAV or FFmpeg command line | P-02 | Pending, settled in M1 |
| Encode | FFmpeg command line, raw frames on stdin | D-10, D-11 | Accepted |
| Tracker | EdgeTAM, FP32, native 1024 | D-03, D-04 | Accepted |
| Matting | MatAnyone 2, crop budget 0.42 MP | D-05 | Accepted |
| Runtime | PyTorch CUDA 12.6 | D-02 | Accepted |
| Packaging | PyInstaller one-folder + installer | D-13 | Accepted |

## 9. Extension points

- **Matting module interface** (`06` section 5): replacing MatAnyone 2 (for example by MatAnyone-E if its weights are released, E-R09) changes one worker.
- **Engine boundary** (`04`): the UI talks only through the message protocol, so the Python engine could later become an ONNX/Rust engine, or the UI could become a Tauri shell, without rewriting the other side (D-12, E-R01).

## 10. Open design points

| ID | Question | Settled by |
|---|---|---|
| P-01 | Proxy format, size and where it lives (RAM only vs short-lived disk file) | M1 measurement against NFR-P3 and NFR-D1 |
| P-02 | PyAV vs FFmpeg command line for decode and seek | M1: frame-accurate seek test T-F05, latency T-P03 |
| P-05 | Matting chunk length and overlap | M5: T-Q04 and flicker metric |
