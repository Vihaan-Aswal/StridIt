# Contributing to StridIt

Thank you for your interest in contributing to **StridIt**!

## Development Setup (Windows)

Requires **Python 3.12+** (CI tests on Python `3.12` and `3.15`).

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch FIRST (CUDA 12.6 for GPU dev, or /whl/cpu for CPU-only)
#    Installing torch before StridIt/timm prevents PyPI CPU wheels from overwriting CUDA.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# CPU-only alternative:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install StridIt + dev/test tools + timm
#    (Includes all non-PyTorch transitive runtime deps for EdgeTAM & MatAnyone-E:
#     omegaconf, Pillow, tqdm, imageio, requests, huggingface-hub, iopath.)
pip install -e ".[dev]" timm

# 4. (Optional — needed only for real-GPU tracking/matting or PyInstaller builds)
pip install hatchling editables setuptools
git clone https://github.com/facebookresearch/EdgeTAM.git vendor\EdgeTAM
git -C vendor\EdgeTAM checkout 7711e012a30a2402c4eaab637bdb00a521302c91
pip install --no-deps --no-build-isolation -e vendor\EdgeTAM

git clone https://github.com/Shuyun-Wang/MatAnyone-E.git vendor\MatAnyone-E
git -C vendor\MatAnyone-E checkout bcd5975be148c56fbc979fe81884546c3cc9ecc7
pip install --no-deps --no-build-isolation -e vendor\MatAnyone-E
```

### FFmpeg for Local Tests
Place portable `ffmpeg.exe` and `ffprobe.exe` on `PATH` or point `STRIDIT_FFMPEG_DIR` to the folder containing them.

### CI Dependency File
GitHub Actions uses `requirements-ci.txt` (bounded cross-OS ranges compatible with Python `3.12` and `3.15` on Linux and Windows) plus CPU-only `torch`. Keep `pyproject.toml` and `requirements-ci.txt` aligned when changing dependency bounds.

## Useful Environment Variables
| Variable | Purpose |
| :--- | :--- |
| `STRIDIT_DATA_DIR` | Override the app data root (models, logs, sessions, config). |
| `STRIDIT_FFMPEG_DIR` | Directory containing `ffmpeg.exe` and `ffprobe.exe`. |
| `STRIDIT_EDGETAM_CKPT` | Explicit path to `edgetam.pt`. |
| `STRIDIT_MATANYONE_E_CKPT` | Explicit path to `matanyone_e.pth`. |
| `STRIDIT_WATCHDOG_VIOLATION_MS` | Override UI stall watchdog threshold in CI (defaults to `100.0 ms` locally). |
| `STRIDIT_DIRTY_RECT_P95_MS` | Override dirty-rect brush timing headroom in CI. |
| `STRIDIT_VIEWER_PAINT_MS` | Override cold offscreen paint timing headroom in CI. |

## Engineering Invariants & Guardrails
- **UI/Worker Boundary (`tests/unit/test_boundaries.py`):** `src/stridit/app/` must **never** import `stridit.workers`, `torch`, `sam2`, `edgetam`, `matanyone2`, or `matanyone_e`.
- **Single Source of Truth (`tests/unit/test_identity.py`):** Define app names, executables, extensions, env vars, and registry keys exclusively in `src/stridit/core/identity.py`.
- **Zero `QGraphicsOpacityEffect`:** Never use `QGraphicsOpacityEffect` in `src/stridit/app/` (causes severe Qt raster/dirty-rect overhead on high-DPI displays).
- **FP32 & 3.2 GB VRAM Cap (`D-04`, `NFR-M1`):** AI workers run FP32 only (`VramGuard` in `src/stridit/workers/vram_guard.py`) with strictly one loaded GPU model at a time inside `GpuWorker`.
- **UI Responsiveness (`T-U01`):** Long-running work never blocks the Qt main thread. `serial_watchdog` tests enforce `<= 100 ms` stalls and must always run standalone with `-n 0`.
- **HiDPI Layout (`T-U07`):** App uses `PassThrough` DPI rounding; keep layouts clean across 100%–200% scaling.
- **Test Isolation (`tests/conftest.py`):** An `autouse` fixture defaults `QT_QPA_PLATFORM=offscreen`, isolates `STRIDIT_DATA_DIR` to a per-test temp directory, and mocks Windows registry writes so tests never touch your real `%LOCALAPPDATA%` or `HKCU\Software\StridIt`.
- **Read-Only Media & Atomic Writes:** Never modify source videos; write configs, projects, and exports atomically (`.partial` → `fsync` → `os.replace`).

## Quality Gates
Run all checks before opening a pull request:

```powershell
ruff format --check src tests
ruff check src tests
mypy --strict --platform win32 src tests
pytest -n 2 tests/unit -q
pytest tests/integration -m "not gpu and not serial_watchdog" -q
pytest -n 0 -m "serial_watchdog and not gpu" -q
```

## Packaging
To build a local Windows portable ZIP (`<repo>\.stridit_dev\build\`):

```powershell
.\packaging\build_release.ps1 -CreateZip
```
