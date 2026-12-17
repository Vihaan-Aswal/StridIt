"""Verification tests for the M0-13 test harness fixtures."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from tests.conftest import UIStallWatchdog


def test_stridit_data_dir_fixture_sets_isolated_env(stridit_data_dir: Path) -> None:
    assert stridit_data_dir.is_dir()


def test_synthetic_clip_factory_creates_valid_mp4(
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    clip = synthetic_clip_factory("tiny.mp4", width=160, height=90, fps=24, duration_sec=0.5)
    assert clip.is_file()
    assert clip.stat().st_size > 0


def test_kill_process_hook_terminates_child(kill_process: Callable[[int], None]) -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert proc.poll() is None
        kill_process(proc.pid)
        returncode = proc.wait(timeout=5.0)
        assert returncode != 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


def test_ui_stall_watchdog_detects_stall_over_100ms(
    ui_stall_watchdog: UIStallWatchdog,
) -> None:
    # Healthy heartbeats produce no violation
    for _ in range(5):
        ui_stall_watchdog.heartbeat()
        time.sleep(0.015)
    assert not ui_stall_watchdog.violations_ms

    # Simulated 140 ms stall triggers both >50 ms warning and >100 ms violation
    time.sleep(0.14)
    assert ui_stall_watchdog.warnings_ms
    assert ui_stall_watchdog.violations_ms
    assert max(ui_stall_watchdog.violations_ms) >= 100.0
