"""Unit and live-reference-PC tests for M0-09 hardware & power probe."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from stridit.core.hardware import (
    driver_meets_minimum,
    parse_driver_version,
    probe_hardware,
    worker_gpu_env,
)


def test_hardware_module_does_not_import_torch() -> None:
    """core/hardware.py must not pull torch into the UI process (docs/14 §4)."""
    assert "torch" not in sys.modules


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("560.94", True),
        ("560.95", True),
        ("610.91", True),
        ("560.76", False),
        ("555.99", False),
        ("", False),
        (None, False),
    ],
)
def test_driver_meets_minimum_p15(raw: str | None, expected: bool) -> None:
    assert driver_meets_minimum(raw) is expected


def test_parse_driver_version() -> None:
    assert parse_driver_version("610.91") == (610, 91)
    assert parse_driver_version("invalid") is None


def test_worker_gpu_env_pins_pci_bus_order() -> None:
    env = worker_gpu_env(0)
    assert env == {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "0",
    }


def test_probe_hardware_handles_missing_nvml(
    stridit_data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_init() -> None:
        raise RuntimeError("NVML not found")

    monkeypatch.setattr("stridit.core.hardware.pynvml.nvmlInit", fail_init)
    report = probe_hardware(stridit_data_dir)
    assert report.gpus == ()
    assert report.selected_gpu is None
    assert report.driver_meets_minimum is False
    assert report.ai_ready is False
    assert report.nvml_error == "NVML not found"
    assert report.data_root_free_gb > 0.0
    assert report.power_source in {"ac", "battery", "unknown"}


def test_probe_hardware_live_reference_pc(stridit_data_dir: Path) -> None:
    """Verify NVML sees the reference PC's NVIDIA GPU, VRAM, and driver >= 560.94."""
    report = probe_hardware(stridit_data_dir)
    if report.nvml_error and "Not Found" in report.nvml_error:
        pytest.skip(f"No NVIDIA GPU / NVML on runner: {report.nvml_error}")
    assert report.nvml_error is None
    assert report.selected_gpu is not None
    assert "NVIDIA" in report.selected_gpu.name.upper() or "GTX" in report.selected_gpu.name.upper()
    assert report.selected_gpu.vram_total_mb >= 3500
    assert report.driver_meets_minimum is True
    assert report.ai_ready is True
    assert report.data_root_free_gb > 0.0
    assert report.power_source in {"ac", "battery", "unknown"}
