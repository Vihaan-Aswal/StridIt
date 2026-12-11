# VMT v2 Backlog (`M7-06`)

Ordered backlog synthesized from owner walkthrough feedback, `docs/12_Evidence_and_Decisions.md` §7 (deferred items with revisit triggers), and polish discovered during M1–M7.

| Priority | Item | Source / Trigger | Notes |
|---|---|---|---|
| **P1** | **Background Worker Pre-Warming** (eliminate 20–30 s first-run cold-start delay) | Owner M7-04 walkthrough feedback | Pre-spawn/warm EdgeTAM (and optionally stage MatAnyone 2 imports) asynchronously after clip open so the first prompt and first matte preview feel instant. |
| **P2** | **Faster / Higher-Quality Matting & Tracking Models** (MatAnyone-E, newer backbones, RTX FP16/TensorRT path) | Owner M7-04 walkthrough feedback, `D-01`, `D-04`, `R-04` | Swap in faster/higher-quality permissive matting (e.g. MatAnyone-E behind `Matter` interface) and auto-enable FP16/TensorRT on RTX GPUs with tensor cores while preserving GTX 1650 Ti FP32 safety. |
| **P3** | **Overall UI & Pipeline Snappiness Tuning** | Owner M7-04 walkthrough feedback | Reduce perceived latency on scrubbing, prompt-to-mask round-trip, crop chunk I/O, and timeline redraws. |
| **P4** | **Occlusion & Re-entry Recovery** (Kalman motion prior, re-ID, automatic re-prompt) | `docs/12` §7, `R-10`, `E-R14`, `E-M37` (`C10` black-frame dropout) | Auto-recover subject after long occlusions or 1-frame dropouts without manual span re-tracking. |
| **P5** | **Multi-Subject Layering** (independent subject masks & mattes in one run) | `docs/12` §7, Owner scope | Track and matte multiple subjects with per-layer export. |
| **P6** | **Bad-Frame Ranking & One-Click Span Repair** | `docs/12` §7, `E-R14`, `T-Q02` flicker flags | Surface flicker/low-confidence frames directly on `MaskStateStrip` for rapid review. |
| **P7** | **16-Bit Alpha & EXR Sequence Export** | `docs/12` §7, Research finding 10 | High-bit-depth VFX/compositing workflows beyond 8-bit PNG / 10-bit ProRes. |
| **P8** | **Signed Per-User Windows Installer (`vmt_installer.iss`) & Final Brand Name (`P-17`)** | `P-11`, `P-17`, `M6B-02`, `M6B-06` | Rename `APP_NAME` in `src/vmt/core/identity.py`, compile Inno Setup installer, and optionally code-sign to eliminate SmartScreen warnings. |
| **P9** | **Batch Render Queue & Persistent Job History** | `docs/09` §7 | Queue multiple clips for unattended overnight tracking/matting/export. |
| **P10** | **ONNX Runtime / DirectML Backend** | `D-02`, `E-R01` | Revisit once EdgeTAM video memory-attention exports cleanly to ONNX (shrinks bundle size & enables non-NVIDIA GPUs). |
| **P11** | **GPU Edge Filters (`wgpu`) & Temporal Reprojection** | `docs/12` §7, `R-01` | Faster 4K edge refinement if 0.42 MP crop softness is noticed on wide shots. |
| **P12** | **Audio Playback & EDL/XML Timeline Export** | `docs/09` §7, `M1-07` | Optional audio scrubbing/playback and NLE timeline interchange. |
