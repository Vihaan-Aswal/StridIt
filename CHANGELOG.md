# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `PB-01`: Initial repository scaffolding (`src/vmt/`, `tests/`, `spikes/`, `third_party/licenses/`), `.gitignore`, `pyproject.toml`, `CONTRIBUTING.md`, `TASKS.md`, and `CHANGELOG.md`.
- `PB-05`: Isolated working name and application identifiers in `src/vmt/core/identity.py` (`P-17`) with unit tests in `tests/unit/test_identity.py`.
- `PB-06`: Documented minimum Windows NVIDIA driver versions for CUDA 12.6 (`>= 560.76` GA, `>= 560.94` Update 1/2) from NVIDIA release notes in `docs/12_Evidence_and_Decisions.md` (`E-R17`, `P-15`).
- `PB-02`: Installed portable Gyan.FFmpeg 9.1 on `D:\` (prepending `bin\` in `scripts/dev_env.ps1`), created `.venv` (Python 3.15.2) with `torch 2.14.1+cu126`, `EdgeTAM` (`7711e012a30a2402c4eaab637bdb00a521302c91`), `MatAnyone2` (`0079197acd6d16a741f71558809c06c586c579e0`), `PySide6`, `opencv-python`, `nvidia-ml-py`, `pytest`, `ruff`, and `mypy`; wrote `requirements.lock` and verified dependency licenses in `docs/11_Compliance_and_Packaging.md` §2.
- `PB-12`: Verified NVIDIA driver `610.91` (`>= 560.94`), PyTorch CUDA 12.6, NVML process detection on GTX 1650 Ti, `h264_nvenc`, and post-reset disk space (`E-M10` in `docs/12_Evidence_and_Decisions.md`).
- `PB-13`: Generated 7 edge-case media samples and `manifest.json` in `D:\Video Masking Project Downloads\footage\samples\`.
- `PB-08`: Added `spikes/bench_qt_viewer.py` and measured `QImage` vs `QOpenGLWidget` 720p RGB24/RGBA32 latency at 100% and 200% scaling (`E-M12`, all p95 <= 10.51 ms vs 33 ms `NFR-P3`).
- `PB-09` & MatAnyone2 check: Verified 5-frame MatAnyone2 FP32 CUDA run (`E-M11`, 0.260 s/frame, 717.1 MB peak VRAM, weight SHA-256 recorded); installed `timm==1.0.31` (Apache-2.0) for EdgeTAM; added `spikes/bench_edgetam_memory.py` and measured 100/200/300 frames (`E-M13`, confirming ~12.6 MB/frame growth and setting provisional segment length `<= 150` frames).
- `PB-07`: Installed `pyinstaller==6.22.3` (license recorded in `docs/11`), built `--onedir` `smoke_frozen.exe` (`4257.7 MB`) via `spikes/smoke_frozen.py` / `spikes/smoke_frozen.spec`, and verified 5-frame EdgeTAM track + 5-frame MatAnyone2 matte on GPU with Python stripped from `PATH` (`E-M14`, `P-16`).
- `PB-09` follow-up & `PB-04`/`PB-10`/`PB-11` prep: Measured EdgeTAM with `offload_video_to_cpu=True` on 100/200/300 frames (`E-M15`, 885.5 MB NVML VRAM and 5.13 GB peak RAM at 6.13 fps for 300 frames, restoring 300-frame `P-10` segment recommendation); generated `S1` + Resolve test clips/mattes and `CHECKLIST.md` in `D:\Video Masking Project Downloads\footage\resolve_tests\`; cleaned up `D:\Video Masking Project Downloads\tmp\pb07\`.
- `PB-10` & `PB-11`: Recorded DaVinci Resolve 21 audit results (`audit.md`, `E-M16`, `E-M17`): `PB-10` passed (`T-C01` 0–1023 full range, `P-04` ProRes 422 HQ gray confirmed default, `T-C02` ProRes 4444 embedded alpha usable with Straight alpha); `PB-11` recorded Resolve reading VFR at `avg_frame_rate` (48 fps / 2.0 s) vs `r_frame_rate` (60 fps / 1.6 s) and matching `01:00:00:00` timecode (`P-03` / `T-F09` carried to M2).
- `PB-04`, `PB-03` & Gate PB close-out: Cataloged `C1`, `C2`, `C5`, `C8`–`C12` in `D:\Video Masking Project Downloads\footage\catalog.json` with frame-0 prompt overlays; recreated `spikes/{bench_edgetam,bench_matanyone2,spike_e2e,spike_media}.py` and recorded `E-M18`–`E-M21` on `C9` and `C10`; updated `docs/10_Risk_Register.md` (`R-19`, `R-20`, `R-24`, `R-25`).
- `M0` Batch 1 (`M0-01`, `M0-02`, `M0-03`, `M0-08`, `M0-09`, `M0-13`): Added UI import-boundary & identity checks (`tests/unit/test_boundaries.py`), atomic file writes (`src/vmt/core/atomic.py`), `VMT_DATA_DIR`-aware paths (`src/vmt/core/paths.py`), validated `config.json` persistence (`src/vmt/core/config.py`), rotating file logging (`src/vmt/core/logging_setup.py`, `T-D06`), workspace session manager with Windows exclusive `session.lock` and orphan/`.partial` sweep (`src/vmt/core/workspace.py`, `T-D01`, stub `T-D02`), PyTorch-free hardware/power probe with `560.94` driver check and hybrid-graphics worker GPU pinning (`src/vmt/core/hardware.py`), and shared pytest harness fixtures (`tests/conftest.py`).
- `M0` Batch 2 (`M0-04`, `M0-10`, `M0-05`, `M0-06`, `M0-07`): Added typed error model & `docs/07` §9 user-message catalogue (`src/vmt/core/errors.py`), 4-byte LE length-prefixed JSON IPC protocol (`src/vmt/core/protocol.py`), shared-memory frame/mask transport with 4-block back-pressure cap (`src/vmt/core/shm.py`), binary-stdio worker harness + role switch (`python -m vmt.workers <role>`) + echo worker (`src/vmt/workers/{base,echo,__main__}.py`), and non-blocking `WorkerSupervisor` with <= 2 s crash detection, restart limits, and GPU mutual exclusion (`src/vmt/core/supervisor.py`), verified with 1000-frame SHM and kill/crash integration tests.

## [0.0.0-spec] - 2026-12-04

### Added
- Initial VMT specification set (`docs/00_README.md` through `docs/14_Developer_Guide.md`, v1.2, `CR-03`), `AGENTS.md`, and `scripts/dev_env.ps1`.
