"""NVML + PyTorch 3.2 GB VRAM guard and FP32 precision enforcer (M3-02, D-04, D-07, NFR-M1).

Lives under ``src/stridit/workers/`` so ``src/stridit/app/`` never imports ``torch`` or ``pynvml``.
"""

from __future__ import annotations

import atexit
import contextlib
import gc
import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from stridit.core.config import load_config
from stridit.core.errors import GpuOomError, VramGuardError

logger = logging.getLogger(__name__)

# Measured estimates + 500 MB safety margin (docs/06 §8, E-M44)
SAFETY_MARGIN_BYTES = 500 * 1024 * 1024
TRACKER_ESTIMATE_BYTES = 512 * 1024 * 1024
MATTING_042_ESTIMATE_BYTES = 750 * 1024 * 1024
MATTING_094_ESTIMATE_BYTES = 1750 * 1024 * 1024
MATTING_E_042_ESTIMATE_BYTES = 650 * 1024 * 1024
MATTING_E_094_ESTIMATE_BYTES = 1150 * 1024 * 1024
MATTING_E_207_ESTIMATE_BYTES = 2250 * 1024 * 1024


@dataclass(frozen=True)
class VramSnapshot:
    """Point-in-time NVML + PyTorch GPU memory counters."""

    total_bytes: int
    used_bytes: int
    free_bytes: int
    torch_allocated_bytes: int
    torch_reserved_bytes: int
    torch_peak_allocated_bytes: int


_NVML_LOCK = threading.Lock()
_NVML_INITIALIZED = False
_NVML_HANDLES: dict[int, Any] = {}


def _shutdown_nvml() -> None:
    global _NVML_INITIALIZED
    with _NVML_LOCK:
        if not _NVML_INITIALIZED:
            return
        _NVML_INITIALIZED = False
        _NVML_HANDLES.clear()
        with contextlib.suppress(Exception):
            import pynvml  # type: ignore[import-untyped]

            pynvml.nvmlShutdown()


atexit.register(_shutdown_nvml)


def _query_nvml_bytes(device_index: int) -> tuple[int, int, int]:
    global _NVML_INITIALIZED
    import pynvml

    with _NVML_LOCK:
        if not _NVML_INITIALIZED:
            pynvml.nvmlInit()
            _NVML_INITIALIZED = True
            _NVML_HANDLES.clear()
        try:
            handle = _NVML_HANDLES.get(device_index)
            if handle is None:
                handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
                _NVML_HANDLES[device_index] = handle
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return int(info.total), int(info.used), int(info.free)
        except Exception:
            _NVML_INITIALIZED = False
            _NVML_HANDLES.clear()
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
            raise


class VramGuard:
    """Enforces the 3.2 GB VRAM hard cap, pre-load check, and FP32-only policy."""

    def __init__(
        self,
        *,
        cap_gb: float | None = None,
        device_index: int = 0,
    ) -> None:
        resolved_cap = cap_gb if cap_gb is not None else load_config().vram_cap_gb
        self.cap_gb = float(resolved_cap)
        self.cap_bytes = int(self.cap_gb * (1024**3))
        self.device_index = device_index

    def enforce_fp32(self) -> None:
        """Disable TF32 and enforce FP32-only execution on TU117 (D-04)."""
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    def query_snapshot(self) -> VramSnapshot:
        """Read current NVML and PyTorch CUDA memory counters."""
        import torch

        if not torch.cuda.is_available():
            return VramSnapshot(0, 0, 0, 0, 0, 0)
        total_b, used_b, free_b = _query_nvml_bytes(self.device_index)
        alloc_b = int(torch.cuda.memory_allocated(self.device_index))
        resv_b = int(torch.cuda.memory_reserved(self.device_index))
        peak_b = int(torch.cuda.max_memory_allocated(self.device_index))
        return VramSnapshot(
            total_bytes=total_b,
            used_bytes=used_b,
            free_bytes=free_b,
            torch_allocated_bytes=alloc_b,
            torch_reserved_bytes=resv_b,
            torch_peak_allocated_bytes=peak_b,
        )

    def pre_load_check(self, need_bytes: int) -> VramSnapshot:
        """Verify free VRAM >= need + 500 MB and set PyTorch per-process fraction (T-R02)."""
        import torch

        if not torch.cuda.is_available():
            raise VramGuardError("CUDA GPU is not available.", free="0.0", need="1.0")

        snap = self.query_snapshot()
        required = need_bytes + SAFETY_MARGIN_BYTES
        if snap.free_bytes < required:
            free_gb = snap.free_bytes / float(1024**3)
            need_gb = required / float(1024**3)
            raise VramGuardError(
                f"Insufficient free VRAM: {free_gb:.2f} GB free, {need_gb:.2f} GB required.",
                free=f"{free_gb:.2f}",
                need=f"{need_gb:.2f}",
            )

        if snap.total_bytes > 0:
            fraction = min(1.0, max(0.05, self.cap_bytes / float(snap.total_bytes)))
            torch.cuda.set_per_process_memory_fraction(fraction, self.device_index)
            logger.info(
                "VRAM guard active: cap=%.2f GB (fraction=%.3f of %.2f GB total, free=%.2f GB)",
                self.cap_gb,
                fraction,
                snap.total_bytes / float(1024**3),
                snap.free_bytes / float(1024**3),
            )
        return snap

    def release_cache(self) -> None:
        """Free unused PyTorch CUDA cache cleanly on unload, error, or cancel."""
        import torch

        gc.collect()
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()
            with contextlib.suppress(Exception):
                torch.cuda.ipc_collect()  # type: ignore[no-untyped-call]

    @contextlib.contextmanager
    def guard_cuda_oom(self) -> Iterator[None]:
        """Translate CUDA OOM errors into ``GpuOomError`` (``E_OOM_GPU``) and free cache."""
        import torch

        try:
            yield
        except torch.cuda.OutOfMemoryError as exc:
            self.release_cache()
            raise GpuOomError(f"GPU out of memory (cap {self.cap_gb:.2f} GB): {exc}") from exc
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                self.release_cache()
                raise GpuOomError(f"GPU out of memory (cap {self.cap_gb:.2f} GB): {exc}") from exc
            raise
