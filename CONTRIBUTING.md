# Contributing to StridIt

Thank you for your interest in contributing to **StridIt**!

## Development Setup

```powershell
python -m venv .venv
# Optional (if using local dev_env.ps1 to keep caches/temp on a secondary drive):
# . ".\scripts\dev_env.ps1"
.\.venv\Scripts\Activate.ps1
pip install -e .
pip install ruff mypy pytest pytest-xdist PySide6 numpy opencv-python-headless av psutil nvidia-ml-py timm hydra-core
```

For local FFmpeg-backed tests, place portable `ffmpeg.exe` and `ffprobe.exe` in `<repo>\tools\ffmpeg\` (gitignored) or on `PATH`.

When installing `EdgeTAM` and `MatAnyone-E` from source, install both in editable mode (`pip install -e`) due to their upstream `setup.py` / `hatchling` packaging quirks.

## Engineering Guardrails
- **UI/Worker Boundary:** `src/stridit/app/` must **never** import `stridit.workers`, `torch`, `sam2`, `edgetam`, or `matanyone_e` (enforced by `tests/unit/test_boundaries.py`).
- **Single Source of Truth for Identity:** Define all app names, executables, extensions, and registry keys exclusively in `src/stridit/core/identity.py`.
- **VRAM & Precision:** FP32 only (`<= 3.2 GB` NVML cap on 4 GB GPUs), one loaded GPU model at a time inside `GpuWorker`.
- **Read-Only Media & Atomic Writes:** Never modify source videos; write all project/config/export outputs atomically (`.partial` → `fsync` → `os.replace`).

## Quality Gates
Run all four gates before opening a pull request:

```powershell
ruff format --check src tests
ruff check src tests
mypy --strict src tests
pytest -n 2 --dist loadgroup -m "not serial_watchdog" -q
pytest -q -m serial_watchdog
```
