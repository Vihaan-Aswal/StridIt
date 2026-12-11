"""Binary mask hygiene helpers: small confetti removal and interior hole fill (M3-10)."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray


def clean_binary_mask_u8(mask_u8: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Remove tiny detached confetti islands and fill strictly interior Swiss-cheese holes.

    Preserves outer silhouette edges bit-for-bit (no morphological blur/erosion/dilation)
    while keeping legitimate multi-part limbs and border-touching cutouts intact.
    """
    fg_bin = (mask_u8 > 127).astype(np.uint8)
    fg_area = int(np.count_nonzero(fg_bin))
    if fg_area == 0:
        return mask_u8

    h, w = fg_bin.shape
    num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_fg <= 1:
        return mask_u8

    areas = fg_stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    min_island_px = min(250, max(64, int(fg_area * 0.002)))

    cleaned = np.zeros_like(fg_bin)
    for lbl in range(1, num_fg):
        comp_area = int(fg_stats[lbl, cv2.CC_STAT_AREA])
        if lbl == largest_label or comp_area >= min_island_px:
            cleaned[fg_labels == lbl] = 1

    # Fill strictly interior background holes up to max_hole_px
    bg_bin = (cleaned == 0).astype(np.uint8)
    num_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(bg_bin, connectivity=8)
    max_hole_px = min(2500, max(400, int(fg_area * 0.02)))
    for lbl in range(1, num_bg):
        bx = int(bg_stats[lbl, cv2.CC_STAT_LEFT])
        by = int(bg_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(bg_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(bg_stats[lbl, cv2.CC_STAT_HEIGHT])
        if bx == 0 or by == 0 or (bx + bw) >= w or (by + bh) >= h:
            continue
        if int(bg_stats[lbl, cv2.CC_STAT_AREA]) <= max_hole_px:
            cleaned[bg_labels == lbl] = 1

    return np.ascontiguousarray(cleaned * np.uint8(255), dtype=np.uint8)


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
    if int(np.count_nonzero(fg_bin)) == 0:
        return mask_u8

    h, w = fg_bin.shape
    num_fg, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_fg <= 1:
        return mask_u8

    areas = fg_stats[1:, cv2.CC_STAT_AREA]
    max_area = int(np.max(areas))
    min_keep = max(1, int(max_area * secondary_min_ratio))

    cleaned = np.zeros_like(fg_bin)
    for lbl in range(1, num_fg):
        if int(fg_stats[lbl, cv2.CC_STAT_AREA]) >= min_keep:
            cleaned[fg_labels == lbl] = 1

    # Fill strictly interior background holes (skip any component touching frame border)
    bg_bin = (cleaned == 0).astype(np.uint8)
    num_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(bg_bin, connectivity=8)
    for lbl in range(1, num_bg):
        bx = int(bg_stats[lbl, cv2.CC_STAT_LEFT])
        by = int(bg_stats[lbl, cv2.CC_STAT_TOP])
        bw = int(bg_stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(bg_stats[lbl, cv2.CC_STAT_HEIGHT])
        if bx == 0 or by == 0 or (bx + bw) >= w or (by + bh) >= h:
            continue
        cleaned[bg_labels == lbl] = 1

    return np.ascontiguousarray(cleaned * np.uint8(255), dtype=np.uint8)
