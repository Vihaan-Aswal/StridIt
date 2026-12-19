"""Unattended quality and regression metrics (M7-02, NFR-Q1, NFR-Q2, NFR-Q3, T-Q01..T-Q03)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


def select_baseline_frame_indices(frame_count: int) -> tuple[int, ...]:
    """Select up to 3 representative sorted unique frame indices (~15%, 50%, 85%)."""
    if frame_count <= 0:
        return ()
    if frame_count <= 3:
        return tuple(range(frame_count))
    last = frame_count - 1
    raw = [
        int(round(0.15 * last)),
        int(round(0.50 * last)),
        int(round(0.85 * last)),
    ]
    unique = sorted({max(0, min(last, idx)) for idx in raw})
    return tuple(unique)


def compute_mask_area(mask_u8: NDArray[np.uint8], *, threshold: int = 128) -> int:
    """Count foreground pixels ``>= threshold`` in a uint8 binary or soft-alpha mask."""
    return int(np.count_nonzero(mask_u8 >= threshold))


def compute_lost_track_frames(areas: Sequence[int]) -> list[int]:
    """Return 0-based frame indices where mask area equals zero (NFR-Q1, T-Q01)."""
    return [idx for idx, area in enumerate(areas) if int(area) == 0]


def compute_flicker_flags(
    areas: Sequence[int],
    *,
    threshold_ratio: float = 0.20,
) -> list[dict[str, Any]]:
    """Flag neighbouring frames whose mask area jumps by more than ``threshold_ratio`` (T-Q02)."""
    flags: list[dict[str, Any]] = []
    for idx in range(1, len(areas)):
        prev_area = int(areas[idx - 1])
        cur_area = int(areas[idx])
        if prev_area <= 0:
            continue
        rel_change = abs(cur_area - prev_area) / float(prev_area)
        if rel_change > threshold_ratio:
            flags.append(
                {
                    "frame": idx,
                    "prev_area": prev_area,
                    "area": cur_area,
                    "rel_change": round(rel_change, 4),
                }
            )
    return flags


def compute_binary_iou(
    mask_a: NDArray[np.uint8],
    mask_b: NDArray[np.uint8],
    *,
    threshold: int = 128,
) -> float:
    """Compute binary IoU after thresholding both masks at ``threshold`` (NFR-Q3, T-Q03)."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Mask shape mismatch: {mask_a.shape} vs {mask_b.shape}")
    bin_a = mask_a >= threshold
    bin_b = mask_b >= threshold
    inter = int(np.count_nonzero(bin_a & bin_b))
    union = int(np.count_nonzero(bin_a | bin_b))
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def detect_area_jump_frames(
    areas: dict[int, int],
    *,
    threshold: float = 0.20,
) -> list[int]:
    """Return sorted frame indices where mask area jumps by more than ``threshold`` (T-Q02)."""
    ordered = sorted(areas.keys())
    flagged: list[int] = []
    for i in range(1, len(ordered)):
        prev_f = ordered[i - 1]
        curr_f = ordered[i]
        if curr_f != prev_f + 1:
            continue
        a_prev = max(0, int(areas[prev_f]))
        a_curr = max(0, int(areas[curr_f]))
        denom = max(a_prev, a_curr)
        if denom == 0:
            continue
        if abs(a_curr - a_prev) / float(denom) > threshold:
            flagged.append(curr_f)
    return flagged
