# VMT v0.3.0 — Release Notes (Pre-Audit RC Draft)

> **Status: pre-audit release-candidate draft on branch `v0.3-v0.4-ember`. NOT tagged `v0.3.0`; awaiting Gemini audit before any real release or merge to `main`.**

## v0.3-A — Compositing & edge quality (`E-M49`, committed `b0fcd23` on `v0.3`)

- Foreground color decontamination (clean-room 2-pass blur-fusion) with non-destructive
  `Feather` / `Choke` / `Matte Gamma` edge finishing; Straight vs Premultiplied RGBA.
- Live Edge Finishing sliders + `De-fringe Preview` in Inspector/Viewer (1.37 ms p95),
  `.vmt.json` persistence, export baking, `-alpha_bits 16` ProRes 4444, `png16_sequence` preset.
- `Lock & Re-Track Span` (`Shift+R`), `Box (R)` shortcut, and `MaskStore` `RLock` thread-safety.

## v0.3-B — Zero-wait GPU switching & tougher tracking (`CR-10`, `E-M50`)

- Unified persistent `GpuWorker` (`role='gpu'`) keeping PyTorch/CUDA warm across
  Track <-> Matte switches with strict single-model mutual exclusion:
  `T-P06` pre-warmed 24f C9 preview `17.71 s -> 10.59 s` (`matte_load 1.67 s` vs `7.86 s` cold).
- Clean-room EdgeTAM memory gating (`black_frame` / `area_collapse` / `empty_or_low_logit`)
  with true-luma computation and SAM2 `output_dict` eviction of rejected frames:
  canonical C10 lost frames `166 -> 50` (-70%).
- Unified-GpuWorker `T-P04` (C9 287f Final e2e, same pid track/matte): `142.46 s` total,
  `0.496 s/f` (`track 77.37 s`, `matte_load 2.08 s`, `matte_and_export 61.38 s`),
  `fidelity_ok=true`, peak NVML `1558.1 MB`.

## v0.3-C — CI, cooperative cancel & frozen verification (`E-M51`)

- Windows GitHub Actions CI (`ruff format --check`, `ruff check`, `mypy --strict`,
  `pytest -n 2 -q tests/unit`); `serial_watchdog` marker isolates the T-U01 stall-watchdog
  test from xdist (100 ms threshold unchanged).
- Cooperative matte cancel on `GpuWorker`: daemon stdin reader thread fast-paths
  `matte.cancel` (event set + immediate ack on the shared stdout lock; all CUDA stays
  on the main thread). Real-GPU T-U02: track cancel `0.07 s`, matte cancel `0.166 s`
  via `matte.done`, same pid alive, heartbeat ping OK, no leaks.
- Version bump `0.2.0 -> 0.3.0` (identity + installer), packaging polish.
- Frozen portable build verified empty-cache (`ok=true`, 0 leaked pids, C:\ untouched,
  `ui_torch_loaded=false`, cold launch `1.147 s`).
- 10-clip M7 regression 10/10 PASS; full split pytest 234 parallel + 1 serial watchdog.

## Verified metrics

| Metric | Value | Source |
|---|---|---|
| Unified T-P04 total / per-frame | 142.46 s / 0.496 s/f | `reports\v03b_tp04_unified.json` |
| C10 lost frames (canonical) | 166 -> 50 (-70%) | `verify_v03b_gate.py` draft, `base_*` vs fixed |
| M7 regression | 10/10 PASS, max NVML 1652.0 MB, C10 lost 50 | `reports\v03c_m7_regression.json` |
| Matte cancel (real GPU T-U02) | 0.166 s, same-PID, ping OK | `reports\v03c_tu02_cancel.json` |
| Frozen verify | ok=true, 0 leaks, cold 1.147 s, peak NVML 1341.5 MB | `reports\v03c_frozen_verify.json` |
| Split pytest | 234 passed (parallel) + 1 passed (serial_watchdog) | `ember-5c2\pytest_parallel.log`, `pytest_serial.log` |
| Bundle sizes | 4469.5 MiB / 4.36 GiB unpacked; ZIP 2.74 GiB | `build\dist\VMT`, `VMT-0.3.0-win64-portable.zip` |

## Known caveats

- **C10 `< 15` stretch target PARTIAL / DEFERRED TO CR**: canonical lost is 50, not <15.
  Frame f97 collapses even on a fresh-init session at f72 (SAM2-internal, proven by
  no-eviction control), so gating alone cannot reach <15 on this clip.
- **Size-gate units**: 4.40 GiB / 2.75 GiB gates pass under the project's binary-GiB
  convention (build-script reporting); under a decimal-GB reading the same bytes are
  4.6866 GB / 2.9453 GB. Bundle composition is essentially unchanged from v0.2.0 (+26,317 B).
- **ISCC.exe not installed**: the Inno Setup installer was not built; only the portable
  onedir bundle + ZIP were produced and verified.
- **`--smoke-gpu` uses separate tracker/matting roles** (launcher frozen smoke path),
  so the frozen smoke does not exercise the unified `gpu` dispatch; the app itself
  routes through `role="gpu"`.
