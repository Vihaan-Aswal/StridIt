# VMT Architecture & Rust-First Audit Playbook

> **Trigger prompt:** *"Read `docs/ARCHITECTURE_AUDIT.md`, run the audit, and give me the report."*

This document is a reusable, runnable, **read-only** audit playbook. Whenever triggered, an agent must inspect VMT's latest measured baselines (`docs/12_Evidence_and_Decisions.md`) and run live web/GitHub checks on the external ecosystem to determine whether any major architecture upgrade (Full/Partial Rust rewrite, dropping PyTorch, switching runtimes/models, or shrinking the portable bundle) has become worth doing.

---

## 1. Agent Execution Rules (Read-Only Protocol)

1. **Strictly Read-Only:** Do **NOT** edit any `src/`, `tests/`, `packaging/`, build, or doc files during an audit run unless the owner explicitly asks to update Section 4 (*Last Audit Baseline Snapshot*) afterward.
2. **Ground Internal Numbers in Evidence:** Read the latest `E-Mnn` entries in `docs/12_Evidence_and_Decisions.md` and check actual `D:\Video Masking Project Downloads\build\dist\VMT` / portable `.zip` sizes if present. Never invent numbers or extrapolate unmeasured speedups; write `UNVERIFIED` if a metric is unavailable.
3. **Run Live External Checks:** Perform live web/GitHub lookups for **every** item in Section 3 before declaring its status. Cite exact versions, dates, or repo URLs.
4. **Respect VMT Invariants:**
   - **Target Hardware:** Intel i5-10300H, 16 GB RAM, NVIDIA GTX 1650 Ti 4 GB VRAM (Turing compute 7.5, no tensor cores), `<= 3.2 GB` NVML VRAM cap (`NFR-M1`), FP32 only (`D-04`), single GPU worker at a time (`D-07`). *(Note explicitly if the owner states hardware has changed.)*
   - **Containment & Privacy:** Offline-first with zero telemetry (`FR-Y06`), zero `C:\` writes (`D:\` containment), portable Windows `.zip` delivery (`D-13`, `P-11`).
   - **Licensing:** No GPL/AGPL code linked into VMT's Python/native process (`docs/11_Compliance_and_Packaging.md`); non-commercial `S-Lab License 1.0` applies to `MatAnyone-E`.

---

## 2. The 3-Stage "Rust-First" Decision Checklist

**Mindset:** Assume the default is **YES — write in Rust**. Step down only when a concrete red flag triggers where the real-world difference is negligible, zero, or makes VMT worse.

### Stage 1: Full Rust Rewrite
*(Default: Full Rust — step down to Stage 2 if ANY red flag triggers)*

1. **External-wait dominance:** Will 90%+ of real-world wait time still be spent waiting on external systems (CUDA/GPU kernels for EdgeTAM & MatAnyone-E, external `ffmpeg.exe` encoding, disk I/O)?
2. **Ecosystem / GUI blockers:** Does core logic depend on Python-exclusive or C/CUDA-backed libraries (`PyTorch`, `EdgeTAM`, `MatAnyone-E`) or a mature desktop GUI (`PySide6/Qt`) with no mature Rust equivalent?
3. **Algorithm vs. language:** Is any remaining slowness caused by a fixable algorithm/architecture issue (e.g., process spawn, CUDA context init) rather than Python execution speed?
4. **Requirements churn:** Are core requirements still changing weekly? *(Owner baseline: **NO** once product/UI is finalized; only occasional model/algorithm updates afterward.)*
5. **Team ownership:** Will a team refuse to maintain Rust? *(Owner baseline: **NO** — solo project owned by the user.)*

### Stage 2: Partial Rust Rewrite (PyO3 Extension OR Standalone Rust UI/Worker over JSON + SHM IPC)
*(Default: Hybrid — abort to Stage 3 if ANY unfixable red flag triggers)*

6. **Already compiled under the hood:** Is the target hot path already running compiled C/C++/CUDA code (`NumPy`, `OpenCV`, `PyAV`/`libavcodec`, `PyTorch`, `FFmpeg`, `Qt 6`)?
7. **Surrounding overhead dominates:** Does Python/GPU-worker startup, `torch`/CUDA/Hydra import time, or surrounding I/O dwarf the time spent in the target hot path?
8. **Boundary / copy penalty:** Does the hot path cross the Python–Rust boundary per item, copy massive frame buffers, or call Python callbacks in loops? *(For standalone Rust UI/Worker: does it duplicate IPC/SHM/`VMK1` schemas without eliminating a real bottleneck?)*
9. **GIL / event-loop friction:** Will Rust hold the GIL during heavy work or fight Python's threading / Qt event loop?
10. **Coupling / testability:** Is the target code tightly coupled to Python side effects without automated parity tests?
11. **Dual-toolchain Windows overhead:** Will maintaining two languages, compilers (`cargo` + MSVC + `maturin`/PyInstaller), and debuggers on a Windows-only portable `.zip` workflow outweigh a modest end-to-end gain?

### Stage 3: Verdict & "Why Not Rust?" Mapping

| Triggered Red Flag(s) | Verdict | Concrete Alternative |
|---|---|---|
| Q1 + Q2 (99%+ GPU/FFmpeg + PyTorch-only models) | **Stay in Python** | Keep PyTorch workers; optimize pipeline overlap, SHM zero-copy, and model selection. Revisit Full Rust only when PyTorch can be dropped. |
| Q6 + Q7 + Q11 (hot paths already C/C++/CUDA; `torch` load dominates; dual-toolchain cost) | **Abort Hybrid** | Keep `PySide6` + `NumPy`/`OpenCV`/`PyAV`/`FFmpeg`. Do not add PyO3 or a Rust sidecar for `< 1%` gain and `0 MB` bundle reduction. |
| Q2 cleared (both models export to ONNX/ORT/TensorRT) + Q11 acceptable | **SPIKE / MIGRATE** | Prototype Rust `ort` (ONNX Runtime / Windows ML) worker first to prove FP32 parity, `<= 3.2 GB` NVML, and `< 600 MB` bundle before considering UI migration. |

---

## 3. Architecture, Runtime & Model Upgrade Watchlist (Live Check Triggers)

Run live web/GitHub checks on every row below during each audit and compare against the `v0.2.0` baseline:

| Area | What to Check Live | Flip Trigger (to `SPIKE` or `MIGRATE`) | `v0.2.0` Baseline (2026-12-11) |
|---|---|---|---|
| **Tracker Model & Export** | `EdgeTAM` / SAM-next video tracking ONNX or TensorRT export with full memory-bank parity (`<= 3.2 GB` VRAM, FP32) or faster/more accurate drop-in non-GPL tracker | Official or verified community ONNX/TRT video export with memory bank (no RoPE opset breakage) AND `<= 3.2 GB` NVML | **STAY** (`E-R01`: SAM 2 complex RoPE breaks ONNX opset 17; `EdgeTAM` FP32 runs `~6 fps`, `~500–900 MB` VRAM) |
| **Matting Model & Export** | `MatAnyone-E` (or newer non-GPL matting successor) ONNX / TensorRT export handling Sparse Memory Propagation cleanly | Verified ONNX/TRT export preserving `MatAnyone-E` quality + `Ultra 2.07 MP` within `<= 3.2 GB` NVML, OR a faster/cleaner non-GPL successor | **STAY** (`CR-09`, `E-M44`, `E-M48`: `MatAnyone-E` FP32 sole matter, `0.528 s/f` at `2.07 MP`, `865–1573 MB` NVML) |
| **PyTorch Replacement / Runtime** | **Windows ML (`microsoft/WindowsML`)** + ONNX Runtime (`ort` Rust crate / `onnxruntime-gpu` / Windows-managed EPs), Python 3.15 wheel support, eliminating bundled CUDA DLLs | Both tracker + matting run on Windows ML / `ort` with `<= 3.2 GB` NVML and bundle drops from `4.36 GB` to `< 600 MB` | **STAY** (blocked by tracker ONNX export; PyTorch + CUDA DLLs remain `~3.8 GB` of `4.36 GB` bundle) |
| **PyTorch / GPU Acceleration** | Windows `torch.compile` / Triton / Inductor or FP32 kernel improvements on Turing (`GTX 1650 Ti`, compute 7.5) compatible with frozen PyInstaller `onedir` | `>= 20%` real e2e speedup on `C9`/`C10` in FP32 without breaking frozen portable `.exe` or `<= 3.2 GB` NVML | **STAY** (eager FP32; Triton unavailable on Windows frozen build) |
| **Bundle & Startup Efficiency** | PyTorch/CUDA packaging changes, FFmpeg/PyAV/PySide6 footprint reductions, or GPU worker cold-start (`~7–8 s`) reductions | `>= 500 MB` safe bundle reduction OR `>= 50%` GPU worker cold-start reduction without violating `D-07` | **STAY** (`E-M47`: `4.36 GB` unpacked / `2.74 GB` ZIP; UI cold launch `0.470 s`; GPU worker load `~7.86 s`) |
| **Rust Desktop GUI Maturity** | `slint`, `egui`, `iced`, `tauri` Windows HiDPI, native file/color dialogs, and sub-millisecond `DirtyRoi` video/brush compositing without frame-bridge overhead (`E-R05`) | Native-grade Windows desktop UX + zero-copy video frame painting matching `PySide6` (`0.189 ms` brush p95, `0` stalls `> 100 ms`) **after** PyTorch is dropped | **STAY** (`PySide6` already achieves `0.470 s` launch, `0.189 ms` brush p95, `0` stalls `> 100 ms`) |

---

## 4. Last Audit Baseline Snapshot (`v0.2.0`, 2026-12-11)

- **Version & Evidence:** `VMT v0.2.0` (`main` @ tag `v0.2.0`), grounded in `E-M25`, `E-M39`, `E-M44`–`E-M48`, `E-R01`, `E-R05`.
- **End-to-End Runtime Share (`E-M46`):** `C9` 287f Final = **`138.67 s` (`0.483 s/f`)** — `track 73.18 s` (52.8%) + `matte & overlapped export 64.25 s` (46.3%) = **`99.1%`** GPU + FFmpeg external wait.
- **4K `Ultra 2.07 MP` (`E-M48`):** `C10` `1576x1312` = `load 7.86 s`, `run 12.68 s` (`0.528 s/f`), NVML `865.2 MB <= 3276.8 MB`.
- **Viewer & Brush (`E-M25`, `E-M46`):** Cold launch **`0.470 s`** (`E-M47`), scrub p95 **`10.3–12.7 ms`**, dirty-rect brush p95 **`0.189 ms`**, `0` stalls `> 100 ms`.
- **Storage & Bundle (`E-M46`, `E-M47`):** 1-min 4K peak `sessions\` disk **`77.42 MB`** (`2.67 MB` `MaskStore`, `0.00 MB` active matte disk); `dist\VMT` = **`4,469.4 MB` (`4.36 GB`)**; `VMT-0.2.0-win64-portable.zip` = **`2,808.8 MB` (`2.74 GB`)**.
- **Verdict:** **STAY in Python (`PySide6` + C/C++/CUDA workers)** for both Rust and PyTorch. Re-evaluate Full Rust only when both models export cleanly to ONNX Runtime / Windows ML / TensorRT so PyTorch (`~3.8 GB`, `~7–8 s` cold start) can be eliminated.

---

## 5. Required Standardized Output Format (Copy-Paste Report)

When an agent runs this audit, it must reply using **only** this concise structure:

```markdown
## VMT Architecture Audit Report
- **Audit Date:** YYYY-MM-DD
- **Current VMT Version & Latest Evidence:** `vX.Y.Z` (`E-Mnn`)
- **Hardware Target:** (GTX 1650 Ti 4 GB / FP32 / <= 3.2 GB NVML — or updated target)

### 1. Watchlist Delta Table
| Area | Previous Status | Current Status (Verified) | Flip Trigger Met? | Verdict (`STAY` / `SPIKE` / `MIGRATE`) |
|---|---|---|---|---|
| Tracker Model & Export | ... | ... | Yes/No | ... |
| Matting Model & Export | ... | ... | Yes/No | ... |
| PyTorch Replacement / Runtime | ... | ... | Yes/No | ... |
| PyTorch / GPU Acceleration | ... | ... | Yes/No | ... |
| Bundle & Startup Efficiency | ... | ... | Yes/No | ... |
| Rust Desktop GUI Maturity | ... | ... | Yes/No | ... |

### 2. Rust-First Checklist Summary
- **Stage 1 (Full Rust):** `PASS` / `STEP DOWN` — Triggered red flags: `Q...`
- **Stage 2 (Partial Rust — PyO3 or Standalone Worker/UI):** `PASS` / `ABORT` — Triggered red flags: `Q...`
- **Stage 3 (Final Verdict):** `Stay in Python` / `Spike Partial Rust` / `Spike Full Rust`

### 3. Per-Subsystem ROI Table
| Subsystem | Current Measured Time / Size | Realistic Gain | Worth It? |
|---|---|---|---|
| UI / Viewer | ... | ... | Yes/No |
| MaskStore | ... | ... | Yes/No |
| Media / Export | ... | ... | Yes/No |
| AI Workers | ... | ... | Yes/No |
| Bundle / Startup | ... | ... | Yes/No |

### 4. Top Upgrade Candidates (0–3 Items Rated `SPIKE` or `MIGRATE`)
- *(None — all areas remain `STAY`)* — or list up to 3 concrete candidates with expected ms/s or MB gain and risk.
```
