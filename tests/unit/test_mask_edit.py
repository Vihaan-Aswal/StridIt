"""Unit tests for M4 Batch 1 mask editing engine and MaskStore invalidation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stridit.pipeline.mask_edit import (
    MaskUndoStack,
    apply_brush_segment,
    apply_brush_stroke,
    apply_patch,
    make_mask_patch_edit,
    sample_stroke_prompt_points,
)
from stridit.pipeline.mask_store import MaskStore


def test_brush_segment_interpolates_continuously_without_gaps() -> None:
    mask = np.zeros((100, 200), dtype=np.uint8)
    roi = apply_brush_segment(
        mask, (10.0, 50.0), (190.0, 50.0), radius=6.0, hardness=1.0, erase=False
    )
    assert roi is not None
    # Every pixel along the horizontal centerline must be filled (zero dotted gaps)
    assert bool(np.all(mask[50, 10:191] == 255))


def test_brush_feathering_on_binary_and_soft_alpha() -> None:
    # Soft feather (hardness=0.2) produces smooth 0..255 gradient values
    alpha = np.zeros((80, 80), dtype=np.uint8)
    roi = apply_brush_stroke(alpha, [(40.0, 40.0)], radius=16.0, hardness=0.2, erase=False)
    assert roi is not None
    assert int(alpha[40, 40]) == 255
    assert int(np.count_nonzero((alpha > 0) & (alpha < 255))) > 50

    # Eraser with soft hardness reduces center to 0 while leaving feathered rim
    roi_e = apply_brush_stroke(alpha, [(40.0, 40.0)], radius=10.0, hardness=0.2, erase=True)
    assert roi_e is not None
    assert int(alpha[40, 40]) == 0


def test_sample_stroke_prompt_points_spacing_and_cap() -> None:
    dense_line = [(float(x), 50.0) for x in range(0, 400, 2)]
    sampled = sample_stroke_prompt_points(dense_line, min_spacing_px=30.0, max_points=10)
    assert 2 <= len(sampled) <= 10
    assert sampled[0] == (0.0, 50.0)
    assert sampled[-1][0] >= 360.0


def test_undo_stack_bounds_and_exact_roi_roundtrip() -> None:
    stack = MaskUndoStack(max_steps=60, max_bytes=1024 * 1024)
    base = np.zeros((64, 64), dtype=np.uint8)
    current = base.copy()

    for step in range(55):
        before = current.copy()
        roi = apply_brush_segment(
            current,
            (float(5 + step % 40), 20.0),
            (float(10 + step % 40), 25.0),
            radius=4.0,
            hardness=0.8,
        )
        assert roi is not None
        stack.push(
            make_mask_patch_edit(
                0,
                "mask",
                before,
                current,
                roi,
                prev_key_flag="ai",
                prev_strip_state="ai",
            )
        )

    assert stack.undo_count == 55
    for _ in range(55):
        rec = stack.undo()
        assert rec is not None
        assert hasattr(rec, "before_zlib")
        current = apply_patch(current, rec.roi, rec.before_zlib)  # type: ignore[union-attr]
    assert np.array_equal(current, base)

    # Exceeding max_steps evicts oldest
    for _step in range(70):
        before = current.copy()
        roi = apply_brush_segment(current, (10.0, 10.0), (12.0, 12.0), radius=3.0)
        assert roi is not None
        stack.push(
            make_mask_patch_edit(
                0, "mask", before, current, roi, prev_key_flag="ai", prev_strip_state="ai"
            )
        )
    assert stack.undo_count == 60


def test_mask_store_delete_alpha_invalidates_only_target_frame(tmp_path: Path) -> None:
    store = MaskStore(tmp_path, width=32, height=24, chunk_size=16, cache_key="k1")
    a0 = np.full((24, 32), 120, dtype=np.uint8)
    a1 = np.full((24, 32), 200, dtype=np.uint8)
    store.put_alpha(0, a0)
    store.put_alpha(1, a1)

    assert store.delete_alpha(0) is True
    assert store.has_alpha(0) is False
    assert store.get_alpha(0) is None
    assert store.has_alpha(1) is True
    got1 = store.get_alpha(1)
    assert got1 is not None and np.array_equal(got1, a1)
    assert store.delete_alpha(0) is False
