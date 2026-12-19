"""Offscreen UI integration tests for M4 Batch 2 (M4-05, M4-06, M4-07, T-U05)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.app.shortcuts_dialog import SHORTCUT_ENTRIES, ShortcutsDialog
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.workspace import WorkspaceManager


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _ready_hw() -> HardwareReport:
    gpu = GpuInfo(
        index=0,
        name="NVIDIA GeForce GTX 1650 Ti",
        vram_total_mb=4096,
        vram_free_mb=3600,
        pci_bus_id="0000:01:00.0",
    )
    return HardwareReport(
        gpus=(gpu,),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=200.0,
        power_source="ac",
    )


def _setup_fake_open_clip(
    win: MainWindow, ws: WorkspaceManager, clip_path: Path, *, frames: int = 8
) -> None:
    session = ws.create_session(media_identity={"path": str(clip_path)})
    win._active_session = session
    win._on_clip_opened(
        {
            "path": str(clip_path),
            "display_w": 64,
            "display_h": 48,
            "frame_count": frames,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
        }
    )


def test_range_operations_undo_redo_and_shortcuts_dialog(
    tmp_path: Path,
    stridit_data_dir: Path,
) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=_ready_hw(), show_error_dialogs=False)
    clip = tmp_path / "dummy.mp4"
    clip.write_bytes(b"0" * 1024)
    _setup_fake_open_clip(win, ws, clip, frames=6)
    store = win._mask_store
    assert store is not None

    fg = np.zeros((48, 64), dtype=np.uint8)
    fg[10:30, 15:45] = 255
    store.put_mask(0, fg, key_flag="ai")
    store.put_mask(3, fg, key_flag="ai")

    # Copy from previous frame (0 -> 1)
    win.playback.set_current_frame(1, emit=False)
    assert win.copy_mask_from_neighbor(-1) is True
    got1 = store.get_mask(1)
    assert got1 is not None and np.array_equal(got1, fg)
    assert store.get_key_flag(1) == "locked"
    assert win.undo_edit() is True
    got1_undo = store.get_mask(1)
    assert got1_undo is None or int(np.count_nonzero(got1_undo)) == 0

    def _nz(idx: int) -> int:
        m = store.get_mask(idx)
        return 0 if m is None else int(np.count_nonzero(m))

    # Clear masks in range [1..2] -> frame 0 and 3 untouched
    win.in_frame, win.out_frame = 0, 3
    store.put_mask(1, fg, key_flag="ai")
    store.put_mask(2, fg, key_flag="ai")
    win.in_frame, win.out_frame = 1, 2
    cleared = win.clear_masks_in_range()
    assert cleared == 2
    assert _nz(1) == 0
    assert _nz(0) > 0
    assert win.undo_edit() is True
    assert _nz(1) > 0

    # Shortcuts dialog (M4-07)
    dlg = ShortcutsDialog(win)
    assert dlg.table.rowCount() == len(SHORTCUT_ENTRIES)
    dlg.close()

    win.close()
    app.processEvents()


def test_project_save_move_relink_missing_media_and_autosave_recovery(
    tmp_path: Path,
    stridit_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=_ready_hw(), show_error_dialogs=False)

    clip = tmp_path / "src_clip.mp4"
    clip.write_bytes(b"vmt-test-media-" * 200)
    _setup_fake_open_clip(win, ws, clip, frames=6)
    assert win._mask_store is not None

    win._frame_prompts[0] = ([(32.0, 24.0, 1)], None)
    locked_m = np.zeros((48, 64), dtype=np.uint8)
    locked_m[5:25, 10:50] = 255
    win._mask_store.put_mask(2, locked_m, key_flag="locked")
    win.in_frame, win.out_frame = 1, 4

    proj_file = tmp_path / "my_shot.vmt.json"
    win.save_project_file(proj_file)
    assert proj_file.is_file()

    # Write crash-safe autosave, verify recoverable before clean close
    as_file = win.write_autosave()
    assert as_file is not None and as_file.is_file()
    assert win.has_recoverable_autosave() is True

    # Simulate clean close -> clears autosave
    win.close_video()
    assert win.has_recoverable_autosave() is False

    # Move source clip -> relink on load (T-U05)
    moved_clip = tmp_path / "moved_folder" / "src_clip_renamed.mp4"
    moved_clip.parent.mkdir(parents=True, exist_ok=True)
    clip.replace(moved_clip)

    opened_paths: list[Path] = []
    monkeypatch.setattr(win, "open_video", lambda p: opened_paths.append(p))

    # Missing media declined -> graceful error, no crash
    assert win.load_project_file(proj_file, relink_resolver=lambda _p: None) is False
    assert win.last_error_message is not None and "not found" in win.last_error_message.lower()

    # Relinked to moved file -> loads pending project cleanly
    assert win.load_project_file(proj_file, relink_resolver=lambda _p: moved_clip) is True
    assert opened_paths == [moved_clip]
    assert win._pending_project is not None

    # Apply pending project on clip opened
    _setup_fake_open_clip(win, ws, moved_clip, frames=6)
    assert win._frame_prompts[0][0] == [(32.0, 24.0, 1)]
    assert win.in_frame == 1 and win.out_frame == 4
    got_l = win._mask_store.get_mask(2)
    assert got_l is not None and np.array_equal(got_l, locked_m)
    assert win._mask_store.get_key_flag(2) == "locked"

    win.close()
    app.processEvents()


def test_clear_frame_clear_range_fill_adjacent_and_ui_layout(
    tmp_path: Path,
    stridit_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=_ready_hw(), show_error_dialogs=False)
    clip = tmp_path / "dummy2.mp4"
    clip.write_bytes(b"1" * 1024)
    _setup_fake_open_clip(win, ws, clip, frames=8)
    store = win._mask_store
    assert store is not None

    # Compact 3-button Track bar + dedicated Mask menu + clean Edit menu
    assert win.tools_panel.track_backward_btn.text() == "◀"
    assert win.tools_panel.track_btn.text() == "Track (T)"
    assert win.tools_panel.track_forward_btn.text() == "▶"
    assert win.mask_menu.title() == "&Mask"
    menu_titles = [a.text() for a in win.menuBar().actions()]
    assert "&Mask" in menu_titles

    fg = np.zeros((48, 64), dtype=np.uint8)
    fg[10:30, 15:45] = 255
    store.put_masks_batch({f: (fg, "ai") for f in range(8)}, force=True)
    store.put_alpha(3, fg)
    win._frame_prompts[3] = ([(20.0, 20.0, 1)], None)

    # Clear Frame Mask deletes mask + alpha + key_flag + prompts + viewer mask
    win.playback.set_current_frame(3, emit=False)
    assert win.clear_frame_mask() is True
    assert store.get_mask(3) is None
    assert store.has_alpha(3) is False
    assert store.get_key_flag(3) is None
    assert 3 not in win._frame_prompts
    assert win.viewer_panel._mask_u8 is None

    # Undo restores frame 3 cleanly
    assert win.undo_edit() is True
    assert store.get_mask(3) is not None and store.get_key_flag(3) == "ai"

    # Clear Masks in Range [2..4] deletes only [2..4] without locking them
    win.in_frame, win.out_frame = 2, 4
    assert win.clear_masks_in_range() == 3
    for f in (2, 3, 4):
        assert store.get_mask(f) is None
        assert store.get_key_flag(f) is None
    assert store.get_mask(1) is not None and store.get_mask(5) is not None

    # Fill Mask Gaps in Range [2..4] schedules AI tracking (not static copy) seeded from frame 1
    launched_gaps: list[tuple[str, list[object], int]] = []

    def _spy_launch(
        name: str,
        steps: list[object],
        total_display: int,
        *,
        active_obj_id: int = 1,
    ) -> str:
        assert active_obj_id == 1
        launched_gaps.append((name, steps, total_display))
        return "fake-job"

    monkeypatch.setattr(win, "_launch_tracking_job", _spy_launch)
    assert win.fill_mask_gaps_in_range() == 3
    assert len(launched_gaps) == 1
    assert launched_gaps[0][0] == "Fill Mask Gaps"
    assert launched_gaps[0][2] == 3
    # Verify frames 2..4 were NOT freeze-copied synchronously
    assert store.get_mask(2) is None

    # Brush stroke started on tracked frame loads existing mask into viewer (never wipes)
    win.playback.set_current_frame(5, emit=False)
    win.viewer_panel.set_mask(None)
    win._on_brush_stroke_started()
    loaded_mask: object = win.viewer_panel._mask_u8
    assert isinstance(loaded_mask, np.ndarray) and np.array_equal(loaded_mask, fg)

    win.close()
    app.processEvents()


def test_range_aware_tracking_seeds_write_bounds_and_ai_gap_fill(
    tmp_path: Path,
    stridit_data_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict Range 43-105 tracking, mask-only seed, adjacent frame-42 seed, and gap fill."""
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=_ready_hw(), show_error_dialogs=False)
    clip = tmp_path / "range_clip.mp4"
    clip.write_bytes(b"2" * 1024)
    _setup_fake_open_clip(win, ws, clip, frames=150)
    store = win._mask_store
    assert store is not None

    fg = np.zeros((48, 64), dtype=np.uint8)
    fg[10:30, 15:45] = 255

    recorded: list[tuple[str, list[tuple[object, int, tuple[int, int]]], int]] = []

    def _capture_launch(
        name: str,
        steps: list[tuple[object, int, tuple[int, int]]],
        total_display: int,
        *,
        active_obj_id: int = 1,
    ) -> str:
        assert active_obj_id == 1
        recorded.append((name, steps, total_display))
        return "job-1"

    monkeypatch.setattr(win, "_launch_tracking_job", _capture_launch)

    # 1. Range 43-105 with playhead on adjacent frame 42 seeds from 42, writes 43..105
    win.in_frame, win.out_frame = 43, 105
    win.playback.set_current_frame(42, emit=False)
    win._frame_prompts[42] = ([(20.0, 20.0, 1)], None)
    assert win.start_tracking("smart") == "job-1"
    assert win.last_error_message is None
    assert len(recorded) == 1
    _, steps_1, count_1 = recorded[-1]
    assert count_1 == 63
    assert steps_1[0][1] == 42  # anchor_frame
    assert steps_1[0][2] == (43, 105)  # strict write_bounds

    # 2. Playhead far outside Range 43-105 with empty range shows clear Playhead Outside Range error
    win._frame_prompts.clear()
    win.playback.set_current_frame(10, emit=False)
    assert win.start_tracking("smart") == ""
    err_msg: str | None = win.last_error_message
    assert err_msg is not None
    assert "outside active Range 43–105" in err_msg

    # 3. Existing non-empty AI mask (no raw points) is a valid seed without "No Prompts"
    win.last_error_message = None
    store.put_mask(60, fg, key_flag="ai")
    win.playback.set_current_frame(60, emit=False)
    assert win.start_tracking("smart") == "job-1"
    assert win.last_error_message is None
    assert recorded[-1][1][0][1] == 60
    assert recorded[-1][1][0][2] == (43, 105)

    # 4. Fill Mask Gaps in Range [43..105] after clearing [43..105] with frame 42 masked
    store.delete_frames_batch(range(43, 106))
    store.put_mask(42, fg, key_flag="ai")
    assert win.fill_mask_gaps_in_range() == 63
    gap_name, gap_steps, gap_count = recorded[-1]
    assert gap_name == "Fill Mask Gaps"
    assert gap_count == 63
    assert gap_steps[0][1] == 42
    assert gap_steps[0][2] == (43, 105)

    win.close()
    app.processEvents()
