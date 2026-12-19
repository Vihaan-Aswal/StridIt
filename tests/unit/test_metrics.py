"""Unit tests for M7 regression metrics and thermal slowdown monitor (M7-02, M5-10)."""

from __future__ import annotations

import numpy as np
import pytest

from stridit.core.jobs import ThermalSlowdownMonitor
from stridit.pipeline.metrics import (
    compute_binary_iou,
    compute_flicker_flags,
    compute_lost_track_frames,
    compute_mask_area,
    select_baseline_frame_indices,
)


def test_select_baseline_frame_indices() -> None:
    assert select_baseline_frame_indices(0) == ()
    assert select_baseline_frame_indices(1) == (0,)
    assert select_baseline_frame_indices(2) == (0, 1)
    assert select_baseline_frame_indices(3) == (0, 1, 2)
    assert select_baseline_frame_indices(100) == (15, 50, 84)
    assert select_baseline_frame_indices(287) == (43, 143, 243)


def test_compute_lost_track_frames() -> None:
    assert compute_lost_track_frames([100, 120, 0, 95, 0]) == [2, 4]
    assert compute_lost_track_frames([50, 55, 60]) == []


def test_compute_flicker_flags_boundary() -> None:
    # Exact 20% jump is NOT flagged (> 0.20), 21% IS flagged; 0 -> 100 is skipped (prev_area==0)
    areas = [100, 120, 100, 121, 0, 100]
    flags = compute_flicker_flags(areas, threshold_ratio=0.20)
    assert [f["frame"] for f in flags] == [3, 4]
    assert flags[0]["prev_area"] == 100
    assert flags[0]["area"] == 121
    assert flags[0]["rel_change"] == pytest.approx(0.21, abs=1e-4)
    assert flags[1]["rel_change"] == pytest.approx(1.0, abs=1e-4)


def test_compute_binary_iou_and_area() -> None:
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    assert compute_binary_iou(a, b) == 1.0

    a[:4, :4] = 200
    b[:4, :4] = 128
    assert compute_mask_area(a) == 16
    assert compute_binary_iou(a, b) == 1.0

    b[:, :] = 0
    b[2:6, 2:6] = 255
    # overlap is 2x2 = 4, union = 16 + 16 - 4 = 28
    assert compute_binary_iou(a, b) == pytest.approx(4.0 / 28.0)

    with pytest.raises(ValueError, match="shape mismatch"):
        compute_binary_iou(a, np.zeros((5, 5), dtype=np.uint8))


def test_thermal_slowdown_monitor() -> None:
    mon = ThermalSlowdownMonitor(
        warmup_frames=2,
        baseline_window=4,
        rolling_window=3,
        slowdown_ratio=1.35,
        min_baseline_s=0.05,
    )
    # 2 warmup + 4 baseline at 0.20 s/f
    for _ in range(6):
        spf, slowed = mon.record_frame(0.20)
        assert not slowed
        assert spf == pytest.approx(0.20)
    assert mon.baseline_s == pytest.approx(0.20)

    # Sustained slowdown to 0.30 s/f (1.5x > 1.35x)
    mon.record_frame(0.30)
    spf, slowed = mon.record_frame(0.30)
    assert slowed
    assert spf == pytest.approx(0.30)

    mon.reset()
    assert mon.baseline_s is None
    assert not mon.slowdown_detected
