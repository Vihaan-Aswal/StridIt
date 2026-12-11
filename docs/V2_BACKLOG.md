# VMT v2 Backlog (`M7-06`)

Ordered backlog synthesized from owner walkthrough feedback, `docs/12_Evidence_and_Decisions.md` §7 (deferred items with revisit triggers), and polish discovered during M1–M7.

> **Active `v0.2` Roadmap:** Items marked **`Scheduled (v0.2)`** below are detailed with measured baselines, architecture refactors, and exit gates in [V02_Upgrade_Plan.md](V02_Upgrade_Plan.md) on branch `v0.2`.
> **Architecture & Rust-First Audit Playbook:** Run periodic read-only ecosystem/runtime/Rust audits using [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md).

| Priority | Item | Status | Source / Trigger | Notes |
|---|---|---|---|---|
| **P1** | **Background Worker Pre-Warming** (eliminate 20–30 s first-run cold-start delay) | **Scheduled (`v0.2-B`)** | Owner M7-04 walkthrough feedback | Pre-spawn/warm EdgeTAM asynchronously after clip open (`cancel_event` + `D-07` safe) so the first prompt feels instant. |
| **P2** | **Faster / Higher-Quality Matting & Tracking Models** (`MatAnyone-E` spike, newer backbones, RTX FP16/TensorRT path) | **`MatAnyone-E` Spike (`v0.2-A`/`C`)**; RTX FP16/TRT deferred (`v0.3+`) | Owner M7-04 walkthrough feedback, `D-01`, `D-04`, `R-04` | Benchmark `MatAnyone-E` (FP32, GTX 1650 Ti) behind `Matter` interface in `v0.2-A`; wire in `v0.2-C` via CR if it beats MatAnyone 2. RTX FP16/TRT remains deferred (`D-04`). |
| **P3** | **Overall UI & Pipeline Snappiness Tuning** (SHM crop/alpha streaming, full-res export alpha, dirty-rect brush compositing, overlapped export) | **Scheduled (`v0.2-B`)** | Owner M7-04 walkthrough feedback | Eliminates matting disk round-trips, fixes 4K->720p->4K alpha downscale loss, and cuts brush drag CPU by 10–50×. |
| **P4** | **Bad-Frame Ranking & Timeline Flicker Markers** | **Scheduled (`v0.2-C`)** | `docs/12` §7, `E-R14`, `T-Q02` flicker flags | Surface `> 20%` area-jump flicker frames directly on `MaskStateStrip` with Next/Prev navigation. |
| **P5** | **Occlusion & Re-entry Recovery** (Kalman motion prior, re-ID, automatic re-prompt) | Deferred (`v0.3+`) | `docs/12` §7, `R-10`, `E-R14`, `E-M37` (`C10` black-frame dropout) | Auto-recover subject after long occlusions or 1-frame dropouts without manual span re-tracking. |
| **P6** | **Multi-Subject Layering** (independent subject masks & mattes in one run) | Deferred (`v0.3+`) | `docs/12` §7, Owner scope | Track and matte multiple subjects with per-layer export. |
| **P7** | **16-Bit Alpha & EXR Sequence Export** | Deferred (`v0.3+`) | `docs/12` §7, Research finding 10 | High-bit-depth VFX/compositing workflows beyond 8-bit PNG / 10-bit ProRes. |
| **P8** | **Signed Per-User Windows Installer (`vmt_installer.iss`) & Final Brand Name (`P-17`)** | Deferred (`v0.3+`) | `P-11`, `P-17`, `M6B-02`, `M6B-06` | Rename `APP_NAME` in `src/vmt/core/identity.py`, compile Inno Setup installer, and optionally code-sign to eliminate SmartScreen warnings. |
| **P9** | **Batch Render Queue & Persistent Job History** | Deferred (`v0.3+`) | `docs/09` §7 | Queue multiple clips for unattended overnight tracking/matting/export (cleaner after `v0.2-A` controller split). |
| **P10** | **ONNX Runtime / DirectML Backend** | Deferred (`v0.3+`) | `D-02`, `E-R01` | Revisit once EdgeTAM video memory-attention exports cleanly to ONNX (shrinks bundle size below ~4 GB & enables non-NVIDIA GPUs). |
| **P11** | **GPU Edge Filters (`wgpu`) & Temporal Reprojection** | Deferred (`v0.3+`) | `docs/12` §7, `R-01` | Faster 4K edge refinement if 0.42 MP crop softness is noticed after `v0.2-B` full-res alpha preservation. |
| **P12** | **Audio Playback & EDL/XML Timeline Export** | Deferred (`v0.3+`) | `docs/09` §7, `M1-07` | Optional audio scrubbing/playback and NLE timeline interchange. |
