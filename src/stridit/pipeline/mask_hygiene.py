"""Binary mask hygiene helpers: small confetti removal and interior hole fill (M3-10)."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def _fg_bbox(fg_bin: NDArray[np.uint8]) -> tuple[int, int, int, int] | None:
    rows = fg_bin.any(axis=1)
    if not bool(rows.any()):
        return None
    cols = fg_bin.any(axis=0)
    y_idx = np.flatnonzero(rows)
    x_idx = np.flatnonzero(cols)
    return int(x_idx[0]), int(y_idx[0]), int(x_idx[-1]) + 1, int(y_idx[-1]) + 1


def clean_binary_mask_u8(mask_u8: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Remove tiny detached confetti islands and fill strictly interior Swiss-cheese holes.

    Preserves outer silhouette edges bit-for-bit (no morphological blur/erosion/dilation)
    while keeping legitimate multi-part limbs and border-touching cutouts intact.
    """
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    bbox = _fg_bbox(fg_bin)
    if bbox is None:
        return mask_u8

    x0, y0, x1, y1 = bbox
    roi = np.ascontiguousarray(fg_bin[y0:y1, x0:x1])
    fg_area = int(np.count_nonzero(roi))
    if fg_area == 0:
        return mask_u8

    num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    if num_fg <= 1:
        return mask_u8

    if num_fg == 2:
        cleaned = roi.copy()
    else:
        areas = fg_stats[1:, cv2.CC_STAT_AREA]
        largest_label = int(np.argmax(areas)) + 1
        min_island_px = min(250, max(64, int(fg_area * 0.002)))
        keep_fg = np.zeros(num_fg, dtype=np.uint8)
        keep_fg[1:] = (areas >= min_island_px).astype(np.uint8)
        keep_fg[largest_label] = 1
        fg_labels_idx: NDArray[np.intp] = np.asarray(fg_labels, dtype=np.intp)
        cleaned = keep_fg[fg_labels_idx]

    # Fill strictly interior background holes up to max_hole_px.
    # Pad by 1 px of zeros so any pixel touching the bbox exterior is guaranteed border-connected.
    rh, rw = cleaned.shape
    padded_bg = np.ones((rh + 2, rw + 2), dtype=np.uint8)
    padded_bg[1:-1, 1:-1] = (cleaned == 0).astype(np.uint8)
    num_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(padded_bg, connectivity=8)
    max_hole_px = min(2500, max(400, int(fg_area * 0.02)))
    if num_bg > 2:
        bg_areas = bg_stats[1:, cv2.CC_STAT_AREA]
        ext_label = int(bg_labels[0, 0])
        fill_bg = np.zeros(num_bg, dtype=np.uint8)
        fill_bg[1:] = (bg_areas <= max_hole_px).astype(np.uint8)
        if ext_label > 0:
            fill_bg[ext_label] = 0
        if np.any(fill_bg):
            bg_labels_idx: NDArray[np.intp] = np.asarray(bg_labels[1:-1, 1:-1], dtype=np.intp)
            np.bitwise_or(cleaned, fill_bg[bg_labels_idx], out=cleaned)

    cleaned *= np.uint8(255)
    out = np.zeros_like(mask_u8)
    out[y0:y1, x0:x1] = cleaned
    return out


def clean_seed_mask_for_matting(
    mask_u8: NDArray[np.uint8],
    *,
    secondary_min_ratio: float = 0.05,
) -> NDArray[np.uint8]:
    """Morphological seed-mask hygiene before matting (v0.2-C, E-M44).

    Keeps the largest connected component (plus any secondary component >=
    ``secondary_min_ratio`` of the largest area so legitimate multi-part limbs
    survive while floating specks are removed) and fills all strictly interior
    background holes (removing EdgeTAM pinholes without altering outer borders).
    """
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    bbox = _fg_bbox(fg_bin)
    if bbox is None:
        return mask_u8

    x0, y0, x1, y1 = bbox
    roi = np.ascontiguousarray(fg_bin[y0:y1, x0:x1])
    num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
    if num_fg <= 1:
        return mask_u8

    if num_fg == 2:
        cleaned = roi.copy()
    else:
        areas = fg_stats[1:, cv2.CC_STAT_AREA]
        max_area = int(np.max(areas))
        min_keep = max(1, int(max_area * secondary_min_ratio))
        keep_fg = np.zeros(num_fg, dtype=np.uint8)
        keep_fg[1:] = (areas >= min_keep).astype(np.uint8)
        fg_labels_idx = np.asarray(fg_labels, dtype=np.intp)
        cleaned = keep_fg[fg_labels_idx]

    # Fill all strictly interior holes with a single 8-connected floodFill from padded border.
    rh, rw = cleaned.shape
    padded = np.zeros((rh + 2, rw + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = cleaned
    ff_mask = np.zeros((rh + 4, rw + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2, flags=8 | (2 << 8))
    filled = (padded[1:-1, 1:-1] != 2).astype(np.uint8)
    filled *= np.uint8(255)
    out = np.zeros_like(mask_u8)
    out[y0:y1, x0:x1] = filled
    return out
