"""Unit tests for M4 Batch 2: correction spans, BatchMaskEdit, and .vmt.json projects."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stridit.core.errors import BadInputError
from stridit.pipeline.mask_edit import (
    BatchMaskEdit,
    MaskUndoStack,
    apply_patch,
    make_mask_patch_edit,
)
from stridit.pipeline.project import (
    ProjectLockedKey,
    ProjectMediaRef,
    ProjectPrompt,
    ProjectSettings,
    VmtProject,
    autosave_path,
    clear_autosave,
    compute_head_tail_hash,
    decode_mask_b64,
    encode_mask_b64,
    find_autosave,
    load_project,
    relink_project_media,
    save_project,
)
from stridit.pipeline.segments import compute_correction_span


def test_compute_correction_span_stops_at_locked_keys_and_scene_cuts() -> None:
    # Anchor 50, locked at 20 and 80 -> stops at [21, 79]
    s, e = compute_correction_span(50, 0, 100, locked_frames=[20, 50, 80], direction="both")
    assert (s, e) == (21, 79)

    # Scene cut at 35 and 65 tightens span further to [35, 64]
    s2, e2 = compute_correction_span(
        50, 0, 100, locked_frames=[20, 80], scene_cuts=[35, 65], direction="both"
    )
    assert (s2, e2) == (35, 64)

    # Forward-only stops before 80 -> [50, 79]
    sf, ef = compute_correction_span(50, 0, 100, locked_frames=[20, 80], direction="forward")
    assert (sf, ef) == (50, 79)

    # Backward-only stops after 20 -> [21, 50]
    sb, eb = compute_correction_span(50, 0, 100, locked_frames=[20, 80], direction="backward")
    assert (sb, eb) == (21, 50)


def test_batch_mask_edit_undo_redo_single_step() -> None:
    stack = MaskUndoStack()
    b0 = np.zeros((20, 20), dtype=np.uint8)
    a0 = np.full((20, 20), 255, dtype=np.uint8)
    e0 = make_mask_patch_edit(
        0, "mask", b0, a0, (0, 0, 20, 20), prev_key_flag="ai", prev_strip_state="ai"
    )
    e1 = make_mask_patch_edit(
        1, "mask", b0, a0, (0, 0, 20, 20), prev_key_flag="ai", prev_strip_state="ai"
    )
    stack.push(BatchMaskEdit((e0, e1)))
    assert stack.undo_count == 1
    rec = stack.undo()
    assert isinstance(rec, BatchMaskEdit)
    assert np.array_equal(apply_patch(a0, e0.roi, e0.before_zlib), b0)


def test_project_save_load_relink_and_autosave(tmp_path: Path) -> None:
    media = tmp_path / "clip.bin"
    media.write_bytes(b"head-data-" * 100 + b"tail-data-" * 100)
    wrong_media = tmp_path / "other.bin"
    wrong_media.write_bytes(b"different-" * 200)

    mask = np.zeros((36, 64), dtype=np.uint8)
    mask[8:24, 10:40] = 255
    b64 = encode_mask_b64(mask)
    decoded = decode_mask_b64(b64, width=64, height=36)
    assert np.array_equal(decoded, mask)

    proj = VmtProject(
        version=1,
        media=ProjectMediaRef.from_file(media),
        prompts=(ProjectPrompt(frame=0, points=((32.0, 18.0, 1),), box=(10.0, 8.0, 40.0, 24.0)),),
        locked_keys=(ProjectLockedKey(frame=5, width=64, height=36, mask_rle_zlib_base64=b64),),
        settings=ProjectSettings(
            quality="final",
            preset="prores422hq_gray",
            matting_budget_mp=0.94,
            in_frame=2,
            out_frame=30,
        ),
    )
    proj_path = tmp_path / "test.vmt.json"
    size_b = save_project(proj_path, proj)
    assert size_b < 1024 * 1024

    loaded = load_project(proj_path)
    assert loaded.prompts == proj.prompts
    assert loaded.locked_keys == proj.locked_keys
    assert loaded.settings == proj.settings
    assert loaded.media.hash_head_tail == compute_head_tail_hash(media)

    # Relink accepts moved identical file and rejects different file
    moved = tmp_path / "moved_clip.bin"
    moved.write_bytes(media.read_bytes())
    assert relink_project_media(loaded, moved) is True
    assert relink_project_media(loaded, wrong_media) is False

    # Bad version rejected
    bad_p = tmp_path / "bad.vmt.json"
    bad_p.write_text('{"version": 99, "media": {"path": "x"}}', encoding="utf-8")
    with pytest.raises(BadInputError):
        load_project(bad_p)

    # Autosave helpers
    data_root = tmp_path / "stridit_data"
    assert find_autosave(data_root) is None
    as_p = autosave_path(data_root)
    save_project(as_p, proj)
    assert find_autosave(data_root) == as_p
    clear_autosave(data_root)
    assert find_autosave(data_root) is None


def test_mask_store_batched_put_get_and_delete_performance(tmp_path: Path) -> None:
    import time

    from numpy.typing import NDArray

    from stridit.pipeline.mask_store import KeyFlag, MaskStore

    store = MaskStore(tmp_path, width=64, height=48)
    fg = np.zeros((48, 64), dtype=np.uint8)
    fg[8:40, 12:52] = 255

    # Populate 200 frames in one batch
    items: dict[int, tuple[NDArray[np.uint8], KeyFlag]] = {f: (fg, "ai") for f in range(200)}
    written = store.put_masks_batch(items, force=True)
    assert written == 200
    store.put_alpha(10, fg)
    assert store.has_alpha(10) is True

    loaded = store.get_masks_in_range(5, 25)
    assert len(loaded) == 21
    assert np.array_equal(loaded[10], fg)

    # Single-frame delete removes mask, alpha, and key_flag
    assert store.delete_mask(10) is True
    assert store.get_mask(10) is None
    assert store.has_alpha(10) is False
    assert store.get_key_flag(10) is None

    # Batched delete across all remaining frames is fast (single index write)
    t0 = time.perf_counter()
    removed = store.delete_frames_batch(range(200))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert removed == 199
    assert store.list_states() == {}
    assert elapsed_ms < 500.0


def test_find_mask_gaps_left_right_multiple_and_unbounded() -> None:
    from stridit.pipeline.segments import GapFillPlan, find_mask_gaps

    # Single gap [43..105] seeded from adjacent left boundary 42
    gaps = find_mask_gaps(43, 105, masked_frames=[42, 106], total_frames=200)
    assert gaps == [GapFillPlan(gap_start=43, gap_end=105, seed_frame=42, direction="forward")]

    # Leading gap [0..10] seeded backward from frame 11
    gaps_lead = find_mask_gaps(0, 10, masked_frames=[11, 12], total_frames=50)
    assert gaps_lead == [GapFillPlan(gap_start=0, gap_end=10, seed_frame=11, direction="backward")]

    # Multiple gaps inside [0..20]
    gaps_multi = find_mask_gaps(0, 20, masked_frames=[0, 5, 6, 15], total_frames=25)
    assert gaps_multi == [
        GapFillPlan(gap_start=1, gap_end=4, seed_frame=0, direction="forward"),
        GapFillPlan(gap_start=7, gap_end=14, seed_frame=6, direction="forward"),
        GapFillPlan(gap_start=16, gap_end=20, seed_frame=15, direction="forward"),
    ]

    # Unbounded gap with no adjacent masked frame is skipped
    assert find_mask_gaps(10, 20, masked_frames=[0, 40], total_frames=50) == []
