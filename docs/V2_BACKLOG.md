# VMT v2 Backlog (`M7-06`)

Ordered backlog synthesized from owner walkthrough feedback, `docs/12_Evidence_and_Decisions.md` §7 (deferred items with revisit triggers), and polish discovered during M1–M7.

> **Completed `v0.2` Roadmap:** [V02_Upgrade_Plan.md](V02_Upgrade_Plan.md) shipped in `v0.2.0`.
> **Active `v0.3` Roadmap:** [V03_Upgrade_Plan.md](V03_Upgrade_Plan.md) (draft on branch `v0.3`).
> **Architecture & Rust-First Audit Playbook:** Run periodic read-only ecosystem/runtime/Rust audits using [ARCHITECTURE_AUDIT.md](ARCHITECTURE_AUDIT.md).

| Priority | Item | Status | Source / Trigger | Notes |
|---|---|---|---|---|
| **P1** | **Background Worker Pre-Warming** (eliminate 20–30 s first-run cold-start delay) | **Shipped (`v0.2.0`)** | Owner M7-04 walkthrough feedback | Pre-spawn/warm EdgeTAM asynchronously after clip open (`cancel_event` + `D-07` safe) so the first prompt feels instant. |
| **P2** | **Faster / Higher-Quality Matting & Tracking Models** (`MatAnyone-E` spike, newer backbones, RTX FP16/TensorRT path) | **Shipped (`v0.2.0`)** (`MatAnyone-E` sole matter); RTX FP16/TRT deferred (`v0.4+`) | Owner M7-04 walkthrough feedback, `D-01`, `D-04`, `R-04` | Adopted `MatAnyone-E` FP32 + `Ultra 2.07 MP` (`CR-09`, `E-M44`–`E-M48`). RTX FP16/TRT remains deferred (`D-04`). |
| **P3** | **Overall UI & Pipeline Snappiness Tuning** (SHM crop/alpha streaming, full-res export alpha, dirty-rect brush compositing, overlapped export) | **Shipped (`v0.2.0`)** | Owner M7-04 walkthrough feedback | Eliminated matting disk round-trips, fixed 4K->720p->4K alpha downscale loss, and cut brush drag p95 to `0.189 ms`. |
| **P4** | **Bad-Frame Ranking & Timeline Flicker Markers** | **Shipped (`v0.2.0`)** | `docs/12` §7, `E-R14`, `T-Q02` flicker flags | Surfaced `> 20%` area-jump flicker frames directly on `MaskStateStrip` with `Ctrl+Left`/`Ctrl+Right` navigation. |
| **P5** | **Occlusion & Re-entry Recovery** (Kalman motion prior, re-ID, automatic re-prompt) | **Partial (`CR-11`)** — canonical C10 `166 -> 50` (`-70%`) on `v0.3-v0.4-ember`; `< 15` deferred via `CR-11` (f97 proven SAM2-internal) | `docs/12` §7, `R-10`, `E-R14`, `E-M37` (`C10` black-frame dropout) | Clean-room motion/confidence memory gating on EdgeTAM to auto-recover after black-frame dropouts/occlusions. |
| **P6** | **Multi-Subject Layering** (independent subject masks & mattes in one run) | **Implemented (`v0.4-ember`, audited; awaiting owner release prep)** | `docs/12` §7, Owner scope | Track and matte multiple subjects with per-layer export: MaskStore/project schema v2, sequential multi-object tracking/matting, LayersPanel, `active`/`combined`/`separate` export scopes. |
| **P7** | **16-Bit Alpha & EXR Sequence Export** | **Implemented (`v0.3-A` + `v0.4-dev`)** — 16-bit PNG (`v0.3-A`) + 32-bit float OpenEXR matte & linear RGBA (`v0.4-dev`, audited) | `docs/12` §7, Research finding 10 | 16-bit PNG sequence (`float32 -> uint16`) in `v0.3-A`; 32-bit float ZIP16 OpenEXR sequences via bundled FFmpeg in `v0.4-dev`. |
| **P8** | **Signed Per-User Windows Installer (`vmt_installer.iss`) & Final Brand Name (`P-17`)** | Deferred (`v0.3+`) | `P-11`, `P-17`, `M6B-02`, `M6B-06` | Rename `APP_NAME` in `src/vmt/core/identity.py`, compile Inno Setup installer, and optionally code-sign to eliminate SmartScreen warnings. |
| **P9** | **Batch Render Queue & Persistent Job History** | **Implemented (`v0.4-dev`, audited)** — atomic JSON store, `BatchController`, `QueueDialog`, `ExportDialog` Add-to-Queue | `docs/09` §7 | Queue multiple clips for unattended overnight tracking/matting/export (cleaner after `v0.2-A` controller split). |
| **P10** | **ONNX Runtime / DirectML Backend** | Deferred (`v0.3+`) | `D-02`, `E-R01` | Revisit once EdgeTAM video memory-attention exports cleanly to ONNX (shrinks bundle size below ~4 GB & enables non-NVIDIA GPUs). |
| **P11** | **GPU Edge Filters (`wgpu`) & Temporal Reprojection** | Deferred (`v0.3+`) | `docs/12` §7, `R-01` | Faster 4K edge refinement if 0.42 MP crop softness is noticed after `v0.2-B` full-res alpha preservation. |
| **P12** | **Audio Playback & EDL/XML Timeline Export** | **Implemented (`v0.4-ember`, audited; awaiting owner release prep)** | `docs/09` §7, `M1-07` | Audio scrubbing/playback (PyAV decoder + QtMultimedia `QAudioSink`, mute/volume) and NLE timeline interchange (CMX 3600 EDL + Resolve/FCP XML markers). |
