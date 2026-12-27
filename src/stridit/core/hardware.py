"""Hardware, GPU, disk, and power-source probe (M0-09, FR-Y02, FR-Y10, FR-Y11, P-15).

Deliberately does NOT import ``torch`` so the UI process stays PyTorch-free
(docs/14 §4). Uses ``pynvml`` (nvidia-ml-py), ``psutil``, and Win32
``GetSystemPowerStatus`` via ``ctypes``.

Hybrid-graphics worker pinning (FR-Y10, R-25):
Workers spawned by the supervisor receive ``worker_gpu_env(gpu_index)``, which
sets ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` and ``CUDA_VISIBLE_DEVICES=<index>`` so
CUDA always targets the selected discrete NVIDIA GPU rather than an iGPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from stridit.core.paths import get_data_root

logger = logging.getLogger(__name__)

# CUDA 12.6 minimum Windows x86_64 driver (P-15, E-R17).
MIN_NVIDIA_DRIVER_VERSION: tuple[int, int] = (560, 94)
MIN_NVIDIA_DRIVER_STR = "560.94"
MIN_RECOMMENDED_VRAM_MB = 3500

PowerSource = Literal["ac", "battery", "unknown"]


@dataclass(frozen=True)
class GpuInfo:
    """Single NVIDIA GPU entry returned by NVML."""

    index: int
    name: str
    vram_total_mb: int
    vram_free_mb: int
    pci_bus_id: str


@dataclass(frozen=True)
class HardwareReport:
    """Snapshot of host GPU, driver, disk, and power state."""

    gpus: tuple[GpuInfo, ...]
    driver_version: str | None
    driver_meets_minimum: bool
    selected_gpu_index: int | None
    data_root_free_gb: float
    power_source: PowerSource
    nvml_error: str | None = None

    @property
    def selected_gpu(self) -> GpuInfo | None:
        if self.selected_gpu_index is None:
            return None
        for gpu in self.gpus:
            if gpu.index == self.selected_gpu_index:
                return gpu
        return None

    @property
    def ai_ready(self) -> bool:
        """True when a supported NVIDIA GPU and driver >= 560.94 are present."""
        return (
            self.selected_gpu is not None
            and self.driver_meets_minimum
            and self.selected_gpu.vram_total_mb >= MIN_RECOMMENDED_VRAM_MB
        )


def parse_driver_version(version_str: str | None) -> tuple[int, int] | None:
    """Parse an NVIDIA driver version string (e.g. '560.94' or '610.91.0') into (major, minor)."""
    if not version_str:
        return None
    match = re.match(r"^\s*(\d+)\.(\d+)", version_str)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def driver_meets_minimum(version_str: str | None) -> bool:
    """Return True if ``version_str`` is >= MIN_NVIDIA_DRIVER_VERSION (560.94)."""
    parsed = parse_driver_version(version_str)
    if parsed is None:
        return False
    return parsed >= MIN_NVIDIA_DRIVER_VERSION


class _SystemPowerStatus(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


def probe_power_source() -> PowerSource:
    """Query AC vs battery power status via Win32 GetSystemPowerStatus (fallback psutil)."""
    try:
        kernel32 = ctypes.windll.kernel32
        status = _SystemPowerStatus()
        if kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            if status.ACLineStatus == 1:
                return "ac"
            if status.ACLineStatus == 0:
                return "battery"
    except Exception:
        logger.debug("Win32 GetSystemPowerStatus failed; falling back to psutil", exc_info=True)

    import psutil  # type: ignore[import-untyped]

    battery = psutil.sensors_battery()
    if battery is None:
        return "ac"
    return "ac" if battery.power_plugged else "battery"


def probe_free_disk_gb(path: Path | None = None) -> float:
    """Return free disk space in GiB for ``path`` (defaults to runtime data root)."""
    target = path if path is not None else get_data_root()
    probe_dir = target
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent
    usage = shutil.disk_usage(str(probe_dir))
    free_bytes = float(usage.free)
    return round(free_bytes / (1024**3), 2)


def worker_gpu_env(gpu_index: int = 0) -> dict[str, str]:
    """Return environment variables that pin a GPU worker to the NVIDIA GPU (FR-Y10)."""
    return {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(gpu_index),
    }


def _decode_nvml_str(value: str | bytes) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def probe_hardware(data_root: Path | None = None) -> HardwareReport:
    """Probe NVIDIA GPUs, driver version, free disk, and power source."""
    free_gb = probe_free_disk_gb(data_root)
    power = probe_power_source()

    gpus: list[GpuInfo] = []
    driver_str: str | None = None
    nvml_error: str | None = None

    initialized = False
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        initialized = True
        driver_str = _decode_nvml_str(pynvml.nvmlSystemGetDriverVersion())
        count = int(pynvml.nvmlDeviceGetCount())
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = _decode_nvml_str(pynvml.nvmlDeviceGetName(handle))
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            pci = pynvml.nvmlDeviceGetPciInfo(handle)
            bus_id = _decode_nvml_str(getattr(pci, "busId", ""))
            gpus.append(
                GpuInfo(
                    index=idx,
                    name=name,
                    vram_total_mb=int(mem.total // (1024 * 1024)),
                    vram_free_mb=int(mem.free // (1024 * 1024)),
                    pci_bus_id=bus_id,
                )
            )
    except Exception as exc:
        nvml_error = str(exc)
        logger.warning("NVML hardware probe failed: %s", exc)
    finally:
        if initialized:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()

    selected_idx: int | None = None
    if gpus:
        # Prefer the GPU with the largest VRAM (discrete NVIDIA GPU on hybrid systems)
        best = max(gpus, key=lambda g: g.vram_total_mb)
        selected_idx = best.index

    return HardwareReport(
        gpus=tuple(gpus),
        driver_version=driver_str,
        driver_meets_minimum=driver_meets_minimum(driver_str),
        selected_gpu_index=selected_idx,
        data_root_free_gb=free_gb,
        power_source=power,
        nvml_error=nvml_error,
    )
