# VMT v0.3.0 — Release Notes

> **Status: post-audit release candidate on branch `v0.3-v0.4-ember` (`E-M52` verified), ready for final live Explorer smoke test before merging to `main` and tagging `v0.3.0`.**

## Highlights

### Compositing, Edge Finishing & Pro Export (`E-M49`, `E-M52`)
- **Foreground Color Decontamination (De-fringe):** Clean-room 2-pass blur-fusion inside the subject `CropBox` (`0 MB` extra VRAM, bit-exact solid interior `alpha == 1.0`).
- **Live Non-Destructive Edge Controls:** `Feather`, `Choke`, `Matte Gamma`, and `De-fringe Preview` in Inspector/Viewer (`1.37 ms` p95 at 720p), persisted in `.vmt.json` and baked cleanly on export.
- **Alpha Modes & High-Bit-Depth Formats:** Straight vs. Premultiplied RGBA toggle, `-alpha_bits 16` ProRes 4444, **16-bit PNG** (`png16_sequence`, `gray16be`), and **32-bit float OpenEXR** matte (`exr_sequence`, `grayf32le`) + linear-light RGBA (`exr_rgba_sequence`, `gbrapf32le`) sequences via bundled FFmpeg (`ZIP16`), with exact sRGB EOTF, `NaN`/`Inf` sanitization, `1e-4` straight-alpha floor, and probe-grounded 4K size/time estimates.
- **Editing & Thread Safety:** `Lock & Re-Track Span` (`Shift+R`), `Box (R)` shortcut, and full `MaskStore` `RLock` thread-safety with lock-free batch PNG/zlib encoding (0 UI stalls > 100 ms during 20 Hz scrubbing).

### Unified Persistent `GpuWorker` & Occlusion Memory Gating (`CR-10`, `CR-11`, `E-M50`–`E-M52`)
- **Unified `GpuWorker` (`role="gpu"`):** Keeps Python/PyTorch/CUDA warm across `Track <-> Matte` switches with strict single-model mutual exclusion (`D-07` / `CR-10`), cutting pre-warmed 24f `C9` preview from `17.71 s` to **`10.59 s`** (`matte_load 1.67 s` vs `7.86 s` cold) and frozen 24f `C1` matting from `12.57 s` to **`6.22 s`**.
- **Cooperative Matte Cancel:** Daemon stdin reader fast-paths `matte.cancel` with immediate `started` ack and monotonic `cancel_seq` race protection; real-GPU `T-U02` cancels in **`0.191 s`** (`<= 2.0 s`), same PID alive, heartbeat OK, `0` leaks.
- **Occlusion & Black-Frame Memory Gating (`CR-11`):** Clean-room EdgeTAM memory admission gate with true-luma un-normalization and SAM2 `output_dict` non-conditioning eviction cuts canonical `C10` lost frames from **`166` -> `50`** (`-70%`) with `0` regressions on must-track clips (`IoU = 1.0000`).

### SHM-Only Matting Pipeline & Persistent Batch Render Queue (`E-M52`)
- **Zero-Disk SHM Matting:** Retired legacy disk-based matting IPC (`media.crop_chunk`, `matte.run_chunk`), enforced dynamic `512 MiB` SHM chunk sizing (`plan_shm_frame_count`), and surfaced immediate `matte.run_chunk_shm` IPC errors cleanly in `MatteController`.
- **Batch Render Queue:** Persistent atomic JSON queue (`BatchQueueStore`, crash recovery `running -> failed`, `BatchQueueRunner`) with non-blocking Qt `BatchController`, `QueueDialog`, and `ExportDialog` **"Add to Queue..."** for unattended multi-clip matting & export.

### CI, Packaging & Verification (`E-M51`, `E-M52`)
- **Windows CPU GitHub Actions CI:** Automated `ruff format --check`, `ruff check`, `mypy --strict`, and parallel unit tests, with `@pytest.mark.serial_watchdog` isolating `100 ms` UI watchdog tests (threshold unchanged).
- **Portable Release Bundle:** Freshly rebuilt and empty-cache verified `VMT.exe` (`--smoke-gpu` now exercises unified `role="gpu"`).

## Verified Metrics (`E-M52`)

| Metric | Value | Source |
|---|---|---|
| Unified `T-P04` (`C9` 287f Final e2e) | `142.46 s` / `0.496 s/f` (peak NVML `1558.1 MB`) | `reports\v03b_tp04_unified.json` (`E-M50`) |
| `C10` lost frames (canonical) | `166 -> 50` (`-70%`, `CR-11`) | `reports\v030_final_m7_regression.json` |
| 10-clip SHM M7 regression (`role="gpu"`) | **10/10 PASS**, `0` lost & `min_iou=1.0` on all `must_track`, max NVML **`1454.8 MB`** (`<= 3276.8 MB`) | `reports\v030_final_m7_regression.json` |
| Real-GPU matte cancel (`T-U02`) | `track 0.219 s`, `matte 0.191 s` (same PID, ping OK, `0` leaks) | `reports\v03c_tu02_cancel.json` |
| Empty-cache frozen verify (`VMT.exe`) | `ok=true`, `0` leaks, `C:\` untouched, `ui_torch_loaded=false`, cold `1.311 s` (`0.530 s` startup), unified `gpu` smoke `27.421 s` (`matte 6.223 s`), peak NVML **`1236.3 MB`** | `reports\v030_final_frozen_verify.json` |
| Full split pytest + static checks | `268` parallel + `3` serial watchdog = **271 passed**; `ruff` & `mypy --strict` (144 files) exit `0` | Post-audit verification |
| Portable bundle & ZIP sizes | **`4469.5 MiB` (`4.36 GiB <= 4.40 GiB`)** unpacked; **`2808.9 MiB` (`2.74 GiB <= 2.75 GiB`)** ZIP | `build\dist\VMT`, `VMT-0.3.0-win64-portable.zip` |
| Portable ZIP SHA-256 | `782CF22FF02C93422B653280D515521D8088E96BA0293BF53F4A8071511790C6` | `VMT-0.3.0-win64-portable.zip.sha256` |

## Known Caveats

- **`C10` `< 15` stretch target deferred via `CR-11`:** Canonical lost is `50` (`166 -> 50`, `-70%`); frame `f97` collapses even on a fresh-init session at `f72` (proven SAM2-internal), so `< 15` requires a future tracker/re-ID architecture.
- **Size-gate units:** `4.40 GiB` / `2.75 GiB` gates pass under the project's binary-GiB convention (build-script reporting); under decimal GB the same bytes are `~4.69 GB` / `~2.95 GB`.
- **`ISCC.exe` not installed:** Only the portable `onedir` bundle + ZIP were produced and verified (`packaging/vmt_installer.iss` is updated to `0.3.0` for future installer builds).
- **`v0.4.0` scope:** Reserved cleanly for Multi-Subject Layering (`P6`) and Audio Playback / EDL-XML Timeline Export (`P12`).
