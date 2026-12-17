"""Unit tests for native crop-res soft alpha, 4K sharpness, & chunk-local re-matting (v0.2-B)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from stridit.pipeline.mask_store import CropAlphaEntry, MaskStore
from stridit.pipeline.matting import (
    CropBox,
    MattingChunkPlan,
    paste_alpha_to_full_frame,
    select_dirty_matting_chunks,
)


def test_crop_alpha_roundtrip_and_batch(tmp_path: Path) -> None:
    store = MaskStore(tmp_path, width=1280, height=720)
    crop_a = np.linspace(0, 255, 400 * 600, dtype=np.uint8).reshape((600, 400))
    crop_b = np.full((500, 300), 180, dtype=np.uint8)

    store.put_crop_alphas_batch(
        {
            0: CropAlphaEntry(
                alpha_u8=crop_a, crop_box=(1000, 500, 2200, 1700), full_w=3840, full_h=2160
            ),
            1: CropAlphaEntry(
                alpha_u8=crop_b, crop_box=(100, 100, 700, 1100), full_w=1920, full_h=1080
            ),
        }
    )
    assert store.has_crop_alpha(0)
    assert store.has_crop_alpha(1)
    assert not store.has_crop_alpha(2)

    got0 = store.get_crop_alpha(0)
    assert got0 is not None
    assert got0.crop_box == (1000, 500, 2200, 1700)
    assert (got0.full_w, got0.full_h) == (3840, 2160)
    assert np.array_equal(got0.alpha_u8, crop_a)

    # Reload from disk index
    reloaded = MaskStore(tmp_path, width=1280, height=720)
    assert reloaded.has_crop_alpha(0)
    got1 = reloaded.get_crop_alpha(1)
    assert got1 is not None
    assert np.array_equal(got1.alpha_u8, crop_b)

    # Deletion cleans up crop alpha
    assert reloaded.delete_crop_alpha(0)
    assert not reloaded.has_crop_alpha(0)
    reloaded.clear_alpha()
    assert not reloaded.has_crop_alpha(1)


def test_4k_native_crop_alpha_preserves_sharpness_over_720p_upscale(tmp_path: Path) -> None:
    """Prove 4K export via CropAlphaEntry preserves fine hair detail lost by 720p upscale."""
    full_w, full_h = 3840, 2160
    box = CropBox(1200, 400, 2400, 1800)  # 1200x1400 native 4K crop
    # High-frequency alternating 2-px hair strands inside the crop
    native_crop = np.zeros((1400, 1200), dtype=np.uint8)
    for x in range(200, 1000, 4):
        native_crop[200:1200, x : x + 2] = 255

    store = MaskStore(tmp_path, width=1280, height=720)
    store.put_crop_alpha(0, native_crop, (box.x0, box.y0, box.x1, box.y1), full_w, full_h)

    # Path A: v0.2-B native crop paste-back
    entry = store.get_crop_alpha(0)
    assert entry is not None
    exported_native = paste_alpha_to_full_frame(
        entry.alpha_u8, CropBox(*entry.crop_box), full_w, full_h
    )

    # Path B: v0.1.0 legacy 4K -> 720p -> 4K round-trip
    proxy_720p = cv2.resize(exported_native, (1280, 720), interpolation=cv2.INTER_AREA)
    exported_legacy = cv2.resize(proxy_720p, (full_w, full_h), interpolation=cv2.INTER_CUBIC)

    # Compare horizontal gradient energy (sharpness) in the hair region
    roi_native = exported_native[600:1600, 1400:2200].astype(np.float32)
    roi_legacy = exported_legacy[600:1600, 1400:2200].astype(np.float32)
    grad_native = float(np.mean(np.abs(np.diff(roi_native, axis=1))))
    grad_legacy = float(np.mean(np.abs(np.diff(roi_legacy, axis=1))))

    assert grad_native > 100.0
    assert grad_native > grad_legacy * 4.0, (
        f"Native crop-res alpha ({grad_native:.1f}) must beat 720p upscale ({grad_legacy:.1f})"
    )


def test_select_dirty_matting_chunks_only_returns_affected() -> None:
    box = CropBox(0, 0, 400, 400)
    chunks = [
        MattingChunkPlan(0, 0, 47, 0, False, box, 400, 400, 1.0, 1.0, overlap_prev=0),
        MattingChunkPlan(1, 44, 95, 44, False, box, 400, 400, 1.0, 1.0, overlap_prev=4),
        MattingChunkPlan(2, 92, 143, 92, False, box, 400, 400, 1.0, 1.0, overlap_prev=4),
    ]
    # Dirty frame in middle of chunk 1 -> only chunk 1
    sel_mid = select_dirty_matting_chunks(chunks, {60})
    assert [c.chunk_index for c in sel_mid] == [1]

    # Dirty frame in overlap [44..47] -> chunks 0 and 1
    sel_ov = select_dirty_matting_chunks(chunks, {45})
    assert [c.chunk_index for c in sel_ov] == [0, 1]

    # Empty dirty set -> empty
    assert select_dirty_matting_chunks(chunks, set()) == []
