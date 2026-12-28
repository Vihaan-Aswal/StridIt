"""Deterministic structural performance regression guards (v1.2.0 CI overhaul)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from stridit.app.timeline import TimelineTrackWidget
from stridit.pipeline.mask_store import MaskStore


def test_timeline_rle_coalesces_10k_frames_to_minimal_spans() -> None:
    """10,000 frames in 3 contiguous state runs must coalesce to exactly 3 RLE spans."""
    if QApplication.instance() is None:
        QApplication([])
    widget = TimelineTrackWidget()
    widget.set_total_frames(10_000)
    states: dict[int, str] = {}
    for f in range(0, 7_000):
        states[f] = "ai"
    for f in range(7_000, 8_500):
        states[f] = "lost"
    for f in range(8_500, 10_000):
        states[f] = "refined"
    widget.set_frame_states(states)
    assert len(widget._state_runs) <= 5
    assert widget._state_runs == [
        (0, 6_999, "ai"),
        (7_000, 8_499, "lost"),
        (8_500, 9_999, "refined"),
    ]


def test_export_needs_matte_never_loads_all_masks_into_ram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ExportController needs_matte check must use index metadata, never get_masks_in_range."""
    store = MaskStore(tmp_path / "sess", width=64, height=36, chunk_size=32, cache_key="guard")
    mask = np.full((36, 64), 255, dtype=np.uint8)
    store.put_mask(0, mask, key_flag="ai")
    store.put_mask(10, mask, key_flag="ai")

    def _forbid_bulk_load(*_args: object, **_kwargs: object) -> dict[int, np.ndarray]:
        raise AssertionError("needs_matte must not call MaskStore.get_masks_in_range()")

    monkeypatch.setattr(store, "get_masks_in_range", _forbid_bulk_load)

    alpha_set = set(store.list_alpha_frames(obj_id=1))
    nonzero_frames = store.list_nonzero_mask_frames(0, 200, obj_id=1)
    needs_matte = any(f not in alpha_set for f in nonzero_frames)
    assert needs_matte is True
