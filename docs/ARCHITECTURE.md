# StridIt Architecture Overview

StridIt is a multi-process Python + PySide6 desktop application designed to deliver responsive 60 fps UI interaction while keeping PyTorch/CUDA strictly isolated and within a `3.2 GB` NVML VRAM ceiling on 4 GB NVIDIA GPUs.

## Process Isolation
- **UI Process (`src/stridit/app/`):** Pure PySide6 + NumPy + OpenCV UI. Enforced by automated boundary tests (`tests/unit/test_boundaries.py`) to **never** import `stridit.workers`, `torch`, `sam2`, `edgetam`, `matanyone2`, or `matanyone_e`.
- **MediaWorker (`src/stridit/workers/media.py`):** Dedicated PyAV/FFmpeg process for source probing, packet-PTS frame indexing, MJPEG proxy generation, LRU-cached proxy decoding, and full-resolution crop extraction.
- **Unified `GpuWorker` (`src/stridit/workers/gpu.py`):** Single persistent CUDA worker process keeping PyTorch warm across `Track <-> Matte` switches while strictly enforcing **one active GPU model at a time** (NVML-verified in-place unload before loading the next model). Uses a daemon stdin reader thread for cooperative `<= 2.0 s` mid-chunk cancel (`track.cancel` and `matte.cancel`) while keeping all PyTorch/CUDA calls strictly on the worker's main thread.
- **ExportWorker (`src/stridit/workers/export.py`):** Dedicated FFmpeg streaming encoder writing atomically to `.partial` files before `fsync` + `os.replace`, with optional bounded 4-slot shared-memory ring (`export.frame_slot`) and `>= 100 ms` progress throttling.
- **Supervisor (`src/stridit/core/supervisor.py`):** Manages worker lifecycles with per-worker `pending_lock`, `Popen` outside the global lock, event-based handshake cancel waits, and concurrent `shutdown_all()`.

## Pooled Zero-Copy Shared-Memory Transport (`src/stridit/core/shm.py`)
- Frame, crop, and matte transfers between workers use a bounded reusable slot pool (`ShmSenderChannel`, `<= 4` active leases) releasing condition locks during allocation and memcpy, coordinated over 4-byte length-prefixed JSON stdio IPC (`core/protocol.py` with `slots=True` and monotonic message IDs).
- Hot-path readers consume zero-copy views via `open_shm_frame`.
- Matting chunks are dynamically sized via `plan_shm_frame_count()` under a `512 MiB` ceiling, eliminating intermediate disk I/O during matting.

## Data Layer & Thread Safety
- **`MaskStore` v3 (`src/stridit/pipeline/mask_store.py`):** Chunked (`32` frames/chunk) per-`obj_id` binary (`packbits+zlib` level 1) and soft-alpha (`PNG` / crop-alpha delta) storage with compact RLE `index.json` (backward-compatible reader for legacy v1/v2 indexes), SHA-256 integrity verification, full `threading.RLock` coverage, split binary (64-chunk) and byte-budgeted alpha/crop (`128 MiB`) LRU caches, and lock-free CPU PNG/zlib encoding/decoding. Ephemeral `.vmk` chunks write with `fsync=False`; `index.json`, `config.json`, and `project.json` keep `fsync=True`.
- **3-Tier User Storage (`src/stridit/core/paths.py`):** Deterministic resolution across (1) Environment override (`STRIDIT_DATA_DIR`), (2) Portable mode (`portable.json` beside `StridIt.exe`), and (3) Installed mode (`HKCU\Software\StridIt\DataDir` via stdlib `winreg`, falling back to `%LOCALAPPDATA%\StridIt`).
- **Audio Playback (`src/stridit/pipeline/audio.py`, `src/stridit/app/audio_player.py`):** Single-thread-owned PyAV `AudioTrackReader` feeding a lock-protected `<= 8 MiB` O(1) circular PCM ring buffer into QtMultimedia's `QAudioSink` (`QT_MEDIA_BACKEND=windows`, `windowsmediaplugin.dll`).
- **Stat-Cached Config & Model Hashing (`src/stridit/core/config.py`, `src/stridit/core/models.py`):** Stat-keyed caches avoid repeated disk reads and SHA-256 re-hashing of multi-hundred-MB weight files while using `hashlib.file_digest` and 256 KiB streaming download hashing.
