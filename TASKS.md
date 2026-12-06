# VMT Task List

Authoritative work-package definitions, dependencies, and gates live in `docs/09_Build_Plan.md`.

## Pre-Build Gate (PB)

- [x] **PB-01**: Repository, `.gitignore`, `pyproject.toml`, commit conventions, task list, changelog
- [x] **PB-02**: Reproducible environment (`.venv`, lock file, pinned versions & git commits, `P-07`)
- [x] **PB-03**: Re-run and record baselines under the lock (`E-M18`–`E-M21`)
- [x] **PB-04**: Collect test footage (`C1`, `C2`, `C5`, `C8`–`C12`, `S1`), `catalog.json`, and frame-0 overlays
- [x] **PB-05**: Working name adopted and all identifiers isolated in `src/vmt/core/identity.py` (`P-17`)
- [x] **PB-06**: Minimum NVIDIA driver for CUDA 12.6 documented with release-notes URL (`P-15`)
- [x] **PB-07**: Frozen-app smoke test (`T-I07`, `P-16`, `R-24`, `E-M14`)
- [x] **PB-08**: Qt viewer latency prototype (`P-06`, `R-03`, `E-M12`)
- [x] **PB-09**: Tracker memory growth at 100, 200 and 300 frames (`P-10`, `R-19`, `E-M13`)
- [x] **PB-10**: Resolve import test (`T-C01`, `T-C02`, `P-04`, `E-M16`, `E-M17`) — **PASS**
- [~] **PB-11**: VFR / offset / timecode check (`P-03`, `FR-M07`, `E-M17`) — Resolve VFR `avg_frame_rate` vs `r_frame_rate` duration mismatch & TC `01:00:00:00` recorded; same-timeline visual alignment deferred to `M1-02`/`M2` (`T-F02`, `T-F09`)
- [x] **PB-12**: Hardware/driver/disk/VRAM check design (`T-I05`, `R-29`)
- [x] **PB-13**: Input-diversity sample set (`R-27`) — generated in `D:\Video Masking Project Downloads\footage\samples\`

## Milestones

- [x] **M0**: Platform skeleton (`M0-01`–`M0-13` implemented; automated `T-D01`, stub `T-D02`, `T-D06` pass; manual 10-min `T-U06` ready via `scripts/run_tu06_sleep_test.py`)
- [ ] **M1**: Media core and viewer (`M1-01` to `M1-12`)
- [ ] **M2**: Export pipeline (`M2-01` to `M2-08`)
- [ ] **M3**: Tracker worker (`M3-01` to `M3-09`)
- [ ] **M4**: Interactive editor (`M4-01` to `M4-08`)
- [ ] **M5**: Matting & Final jobs (`M5-01` to `M5-09`)
- [ ] **M6**: Compliance & packaging (`M6A-01` to `M6B-07`)
- [ ] **M7**: Hardening & release (`M7-01` to `M7-06`)
