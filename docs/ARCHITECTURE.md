# StridIt Architecture Overview

StridIt is a multi-process Python + PySide6 desktop application designed to deliver responsive 60 fps UI interaction while keeping PyTorch/CUDA strictly isolated and within a `3.2 GB` NVML VRAM ceiling on 4 GB NVIDIA GPUs.

## Process Isolation
- **UI Process (`src/stridit/app/`):** Pure PySide6 + NumPy + OpenCV UI. Enforced by automated boundary tests (`tests/unit/test_boundaries.py`) to **never** import `vmt.workers`, `torch`, `sam2`, `edgetam`, or `matanyone_e`.
- **MediaWorker (`src/stridit/workers/media.py`):** Dedicated PyAV/FFmpeg process for source probing, frame indexing, MJPEG proxy generation, LRU-cached proxy decoding, and full-resolution crop extraction.
- **Unified `GpuWorker` (`src/stridit/workers/gpu.py`):** Single persistent CUDA worker process keeping PyTorch warm across `Track <-> Matte` switches while strictly enforcing **one active GPU model at a time** (NVML-verified in-place unload before loading the next model). Uses a daemon stdin reader thread for cooperative `<= 2.0 s` mid-chunk matting cancel while keeping all PyTorch/CUDA calls strictly on the worker's main thread.
- **ExportWorker (`src/stridit/workers/export.py`):** Dedicated FFmpeg streaming encoder writing atomically to `.partial` files before `fsync` + `os.replace`.

## Zero-Disk Shared-Memory Transport (`src/stridit/core/shm.py`)
- Frame, crop, and matte transfers between workers use named OS shared-memory blocks (`stridit-<session>-<role>-<seq>`) coordinated over 4-byte length-prefixed JSON stdio IPC.
- Matting chunks are dynamically sized via `plan_shm_frame_count()` under a `512 MiB` ceiling, eliminating intermediate disk I/O during matting.

## Data Layer & Thread Safety
- **`MaskStore` v2 (`src/stridit/pipeline/mask_store.py`):** Chunked (`32` frames/chunk) per-`obj_id` binary (`packbits+zlib`) and soft-alpha (`PNG`) storage with SHA-256 integrity verification, full `threading.RLock` coverage, and lock-free CPU PNG/zlib encoding/decoding to keep the GUI thread well below the `100 ms` responsiveness watchdog.
- **3-Tier User Storage (`src/stridit/core/paths.py`):** Deterministic resolution across (1) Environment override (`STRIDIT_DATA_DIR` / legacy `STRIDIT_DATA_DIR`), (2) Portable mode (`portable.json` beside `StridIt.exe`), and (3) Installed mode (`HKCU\Software\StridIt` via stdlib `winreg`, falling back to `%LOCALAPPDATA%\StridIt`).
- **Audio Playback (`src/stridit/pipeline/audio.py`, `src/stridit/app/audio_player.py`):** Single-thread-owned PyAV `AudioTrackReader` feeding a lock-protected `<= 8 MiB` PCM ring buffer into QtMultimedia's `QAudioSink` (`QT_MEDIA_BACKEND=windows`, `windowsmediaplugin.dll`).
