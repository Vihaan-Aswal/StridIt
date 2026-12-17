"""Unit tests for binary mask hole-filling and confetti-island cleanup (M3-10)."""

from __future__ import annotations

import numpy as np

from stridit.pipeline.mask_hygiene import clean_binary_mask_u8, clean_seed_mask_for_matting


def test_clean_binary_mask_fills_interior_holes_and_preserves_border_cutouts() -> None:
    mask = np.zeros((240, 320), dtype=np.uint8)
    # Main solid subject rectangle (180x200 = 36,000 px)
    mask[30:210, 60:260] = 255
    # Two interior Swiss-cheese holes (20x20 = 400 px and 10x15 = 150 px)
    mask[70:90, 100:120] = 0
    mask[130:145, 180:190] = 0
    # Large enclosed loop (> 2500 px, e.g. 60x60 = 3600 px) should remain open
    mask[100:160, 110:170] = 0

    # Border-touching cutout at the bottom edge should remain open
    mask[190:210, 200:220] = 0
    mask[210:240, 200:220] = 0  # already 0, touches bottom border y=240

    # Wait: make a U-shaped cutout touching image border y=239
    mask[200:240, 230:250] = 255
    mask[220:240, 235:245] = 0

    cleaned = clean_binary_mask_u8(mask)
    assert np.all(cleaned[70:90, 100:120] == 255)
    assert np.all(cleaned[130:145, 180:190] == 255)
    assert np.all(cleaned[100:160, 110:170] == 0)
    assert np.all(cleaned[220:240, 235:245] == 0)


def test_clean_binary_mask_removes_confetti_and_keeps_limbs() -> None:
    mask = np.zeros((240, 320), dtype=np.uint8)
    # Main torso (120x120 = 14,400 px)
    mask[60:180, 100:220] = 255
    # Small background confetti speckles (4x5 = 20 px, 5x6 = 30 px)
    mask[15:19, 20:25] = 255
    mask[200:205, 280:286] = 255
    # Legitimate secondary detached limb (25x20 = 500 px >= min_island_px=64)
    mask[80:105, 40:60] = 255

    cleaned = clean_binary_mask_u8(mask)
    assert np.all(cleaned[15:19, 20:25] == 0)
    assert np.all(cleaned[200:205, 280:286] == 0)
    assert np.all(cleaned[80:105, 40:60] == 255)


def test_clean_binary_mask_preserves_outer_edges_bit_for_bit() -> None:
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[40:160, 50:150] = 255
    cleaned = clean_binary_mask_u8(mask)
    assert np.array_equal(cleaned, mask)


def test_clean_masks_handle_many_islands_and_holes() -> None:
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[40:200, 60:260] = 255
    # 50 interior 2x2 holes
    for i in range(50):
        y = 50 + (i // 10) * 12
        x = 70 + (i % 10) * 16
        mask[y : y + 2, x : x + 2] = 0
    # 40 tiny 2x2 confetti islands outside
    for i in range(40):
        y = 4 + (i // 20) * 10
        x = 4 + (i % 20) * 14
        mask[y : y + 2, x : x + 2] = 255

    expected = np.zeros((240, 320), dtype=np.uint8)
    expected[40:200, 60:260] = 255
    assert np.array_equal(clean_binary_mask_u8(mask), expected)
    assert np.array_equal(clean_seed_mask_for_matting(mask), expected)
