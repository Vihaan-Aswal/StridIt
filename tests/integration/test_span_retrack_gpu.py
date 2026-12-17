"""Real GPU integration test for M4-02 / T-Q06 span-limited re-propagation."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.core.models import resolve_model_path
from stridit.core.workspace import WorkspaceManager

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]

C9_CLIP = Path(r".stridit_dev\fixtures\clips\C9_person_1080p.mp4")


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _spin_until(app: QApplication, pred: object, *, timeout_s: float = 90.0) -> bool:
    assert callable(pred)
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 15)
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


def test_m4_tq06_span_limited_retrack_preserves_locked_and_outside_frames(
    stridit_data_dir: Path,
) -> None:
    """T-Q06: Mid-clip correction re-tracks only affected span, preserving locked keys."""
    if resolve_model_path("edgetam") is None or not C9_CLIP.exists():
        pytest.skip("EdgeTAM weights or C9_person_1080p.mp4 not accessible")

    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    if not win.hardware.ai_ready:
        win.close()
        pytest.skip("CUDA GPU not ready")

    try:
        win.open_video(C9_CLIP)
        assert _spin_until(
            app,
            lambda: win.current_source_info is not None and win._mask_store is not None,
            timeout_s=20.0,
        )
        store = win._mask_store
        assert store is not None

        # Initial track over range [0..20] from frame 0
        win.playback.set_current_frame(0, emit=False)
        win.set_in_point()
        win.playback.set_current_frame(20, emit=False)
        win.set_out_point()
        win.playback.set_current_frame(0, emit=False)

        win.viewer_panel.point_prompted.emit(620.0, 310.0, 1)
        assert _spin_until(app, lambda: not win._prompt_inflight and store.get_mask(0) is not None)
        win.start_tracking("range")
        assert _spin_until(
            app, lambda: win._active_track_run_id is None and win._active_job_id is None
        )

        # Lock frame 16 with a distinct sentinel mask and attach soft alpha to frames 16..20
        sentinel = np.zeros((store.height, store.width), dtype=np.uint8)
        sentinel[10:50, 10:50] = 255
        store.put_mask(16, sentinel, key_flag="locked", force=True)
        soft_sentinel = np.full((store.height, store.width), 140, dtype=np.uint8)
        for f in range(8, 21):
            store.put_alpha(f, soft_sentinel)

        outside_before = {f: store.get_mask(f) for f in range(17, 21)}
        for f, m in outside_before.items():
            assert m is not None, f"Expected mask at frame {f}"

        # Correct mid-clip frame 8 and run span-limited re-propagation ("span")
        win.playback.set_current_frame(8, emit=False)
        win.viewer_panel.point_prompted.emit(625.0, 315.0, 1)
        assert _spin_until(
            app, lambda: not win._prompt_inflight and store.get_key_flag(8) == "locked"
        )
        win.start_tracking("span")
        assert _spin_until(
            app, lambda: win._active_track_run_id is None and win._active_job_id is None
        )
        assert win.last_error_message is None

        # Locked frame 0, locked frame 16, and outside frames 17..20 must be byte-identical
        got_16 = store.get_mask(16)
        assert got_16 is not None and np.array_equal(got_16, sentinel)
        assert store.get_key_flag(16) == "locked"
        for f, prev_m in outside_before.items():
            cur_m = store.get_mask(f)
            assert cur_m is not None and prev_m is not None
            assert np.array_equal(cur_m, prev_m)
            assert store.has_alpha(f) is True

        # Overwritten AI frames inside span [9..15] had stale soft alpha invalidated
        for f in range(9, 16):
            assert store.has_alpha(f) is False

        # Mid-clip Point (+/−) refinement on already-tracked frame 15 must refine, NEVER wipe
        orig_15 = store.get_mask(15)
        assert orig_15 is not None and int(np.count_nonzero(orig_15)) > 500
        win.playback.set_current_frame(15, emit=False)
        # Add a negative click in the top-left background corner (should preserve subject)
        win.viewer_panel.point_prompted.emit(10.0, 10.0, 0)
        assert _spin_until(
            app, lambda: not win._prompt_inflight and store.get_key_flag(15) == "locked"
        )
        assert win.last_error_message is None
        refined_15 = store.get_mask(15)
        assert refined_15 is not None
        inter = int(np.count_nonzero((orig_15 > 127) & (refined_15 > 127)))
        union = int(np.count_nonzero((orig_15 > 127) | (refined_15 > 127)))
        iou = inter / max(1, union)
        assert iou >= 0.70, f"Mid-clip negative click wiped tracked mask (IoU={iou:.3f})"

        # Clear [5..15] -> Fill Mask Gaps AI-tracks [5..15], leaving 0..4 & 16..20 intact
        before_0_4 = {f: store.get_mask(f) for f in range(5)}
        win.in_frame, win.out_frame = 5, 15
        assert win.clear_masks_in_range() == 11
        assert store.get_mask(10) is None
        assert win.fill_mask_gaps_in_range() == 11
        assert _spin_until(
            app, lambda: win._active_track_run_id is None and win._active_job_id is None
        )
        assert win.last_error_message is None
        retracked_10 = store.get_mask(10)
        assert retracked_10 is not None and int(np.count_nonzero(retracked_10)) > 500
        for f, prev_m in before_0_4.items():
            cur_m = store.get_mask(f)
            assert cur_m is not None and prev_m is not None and np.array_equal(cur_m, prev_m)
        got_16_after = store.get_mask(16)
        assert got_16_after is not None and np.array_equal(got_16_after, sentinel)
    finally:
        win.close()
        app.processEvents()
