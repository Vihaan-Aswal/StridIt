"""Stage 3C tests: LayersPanel, multi-layer viewer, timeline badge, export scope (P6)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QColor, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication, QColorDialog

from stridit.app.export_dialog import ExportDialog
from stridit.app.layers_panel import LayersPanel
from stridit.app.main_window import MainWindow
from stridit.app.timeline import TimelineWidget
from stridit.app.viewer import ViewerWidget, _qimage_to_rgb_array
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.mask_edit import apply_brush_segment
from stridit.pipeline.mask_store import MaskStore
from stridit.pipeline.project import (
    SubjectLayer,
    default_layer_color,
    default_subject_layer,
    load_project,
)

W, H = 320, 240


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _hw() -> HardwareReport:
    gpu = GpuInfo(
        index=0,
        name="NVIDIA GeForce GTX 1650 Ti",
        vram_total_mb=4096,
        vram_free_mb=3500,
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


def _mouse_ev(
    ev_type: QEvent.Type,
    pos: QPointF,
    btn: Qt.MouseButton,
    buttons: Qt.MouseButton,
) -> QMouseEvent:
    return QMouseEvent(
        ev_type,
        pos,
        pos,
        btn,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )


def _make_win(data_dir: Path) -> MainWindow:
    return MainWindow(
        workspace=WorkspaceManager(data_root=data_dir),
        hardware_report=_hw(),
        show_error_dialogs=False,
        enable_prewarm=False,
    )


def _open_fake_clip(win: MainWindow) -> MaskStore:
    session = win.workspace.create_session(media_identity={"path": "D:/fake/c.mp4"})
    win._active_session = session
    win._on_clip_opened(
        {
            "path": "D:/fake/c.mp4",
            "display_w": W,
            "display_h": H,
            "frame_count": 4,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
        }
    )
    store = win._mask_store
    assert store is not None
    return store


def _brush_stroke(win: MainWindow, x0: float, x1: float, y: float = 120.0) -> None:
    win.viewer_panel.mousePressEvent(
        _mouse_ev(
            QEvent.Type.MouseButtonPress,
            QPointF(x0, y),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
        )
    )
    win.viewer_panel.mouseMoveEvent(
        _mouse_ev(
            QEvent.Type.MouseMove,
            QPointF(x1, y),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
        )
    )
    win.viewer_panel.mouseReleaseEvent(
        _mouse_ev(
            QEvent.Type.MouseButtonRelease,
            QPointF(x1, y),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
        )
    )


# -- LayersPanel standalone -----------------------------------------------------


def test_layers_panel_add_select_rename_vis_lock_color_delete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_app()
    panel = LayersPanel()
    published: list[tuple[tuple[SubjectLayer, ...], int]] = []
    panel.layers_changed.connect(lambda layers, active: published.append((layers, active)))
    try:
        assert panel.layers() == (default_subject_layer(1),)
        assert panel.active_obj_id() == 1
        assert panel.delete_btn.isEnabled() is False  # disabled at 1 layer

        panel.add_btn.click()
        assert [layer.obj_id for layer in panel.layers()] == [1, 2]
        assert panel.active_obj_id() == 2  # newly added layer becomes active
        assert panel.delete_btn.isEnabled() is True

        panel.add_btn.click()
        assert [layer.obj_id for layer in panel.layers()] == [1, 2, 3]
        assert panel.layers()[2].color_rgb == default_layer_color(3)

        panel.name_buttons[1].click()  # active selection via row name button
        assert panel.active_obj_id() == 1

        panel.rename_btn.click()
        assert panel._active_rename_edit is not None
        panel._active_rename_edit.setText("Hero")
        panel._active_rename_edit.returnPressed.emit()
        assert panel.layers()[0].name == "Hero"
        assert panel.rename_layer(1, "   ") is False  # blank rename rejected

        panel.visibility_buttons[2].click()
        assert panel.layers()[1].visible is False
        panel.visibility_buttons[2].click()
        assert panel.layers()[1].visible is True

        panel.lock_buttons[3].click()
        assert panel.layers()[2].locked is True

        monkeypatch.setattr(QColorDialog, "getColor", lambda *a, **k: QColor(10, 20, 30))
        panel.swatch_buttons[3].click()
        assert panel._color_popover is not None
        panel._color_popover.custom_btn.click()
        assert panel.layers()[2].color_rgb == (10, 20, 30)
        assert "#0a141e" in panel.swatch_buttons[3].styleSheet()

        assert panel.set_active_layer(99) is False
        panel.set_active_layer(3)
        deleted = panel.layers()  # noqa: F841 (state snapshot before delete)
        monkeypatch.setattr("stridit.app.layers_panel.show_confirm", lambda *a, **k: True)
        panel.delete_btn.click()
        assert [layer.obj_id for layer in panel.layers()] == [1, 2]
        assert panel.active_obj_id() == 1

        assert panel.delete_layer(2) is not None
        assert len(panel.layers()) == 1
        assert panel.delete_btn.isEnabled() is False
        assert panel.delete_layer() is None  # never deletes the last layer
        assert published  # layers_changed fired for real mutations
    finally:
        panel.close()
    assert QColorDialog is not None  # patched class exists


# -- Viewer multi-layer render + cache + locked block ---------------------------


def test_viewer_multilayer_render_cache_and_locked_block() -> None:
    _ensure_app()
    viewer = ViewerWidget()
    viewer.resize(320, 180)
    viewer.show()
    try:
        rgb = np.full((180, 320, 3), 100, dtype=np.uint8)
        img = QImage(rgb.data, 320, 180, 320 * 3, QImage.Format.Format_RGB888).copy()
        m1 = np.zeros((180, 320), dtype=np.uint8)
        m1[40:140, 20:90] = 255
        m2 = np.zeros((180, 320), dtype=np.uint8)
        m2[40:140, 150:220] = 255
        m3 = np.zeros((180, 320), dtype=np.uint8)
        m3[40:140, 250:300] = 255
        layers = (
            SubjectLayer(1, "Subject 1", (235, 55, 55)),
            SubjectLayer(2, "Subject 2", (55, 160, 255)),
            SubjectLayer(3, "Subject 3", (80, 220, 120), visible=False, locked=True),
        )
        viewer.set_frame(0, img, mask_u8=m1.copy())
        viewer.set_subject_layers(layers, 1)
        viewer.set_inactive_layer_masks({2: m2, 3: m3})
        assert viewer._composited is not None
        arr = _qimage_to_rgb_array(viewer._composited)
        active_px = arr[90, 50]
        inactive_px = arr[90, 185]
        hidden_px = arr[90, 270]
        assert int(active_px[0]) > int(active_px[2])  # active tinted red
        assert int(inactive_px[2]) > int(inactive_px[1]) > int(inactive_px[0])  # blue tint
        assert tuple(hidden_px) == (100, 100, 100)  # hidden layer not rendered
        assert tuple(active_px) != tuple(inactive_px)  # distinct colors

        # Brush on active must reuse the cached inactive overlay (no re-blend).
        version_before = viewer.inactive_cache_version
        assert viewer._mask_u8 is not None
        roi = apply_brush_segment(
            viewer._mask_u8, (30.0, 90.0), (60.0, 90.0), radius=12.0, hardness=0.8
        )
        assert roi is not None
        viewer._rebuild_composite(dirty_roi=roi)
        assert viewer.inactive_cache_version == version_before
        dirty_arr = _qimage_to_rgb_array(viewer._composited).copy()
        viewer._rebuild_composite(dirty_roi=None)
        assert viewer.inactive_cache_version == version_before
        assert np.array_equal(dirty_arr, _qimage_to_rgb_array(viewer._composited))

        # Layer-state change invalidates the cache exactly once per rebuild.
        viewer.set_inactive_layer_masks({2: np.zeros_like(m2)})
        assert viewer.inactive_cache_version > version_before

        # Locked active layer: brush + point edits blocked with feedback.
        viewer.set_subject_layers((SubjectLayer(1, "Subject 1", (235, 55, 55), locked=True),), 1)
        blocked: list[str] = []
        points: list[tuple[float, float, int]] = []
        viewer.edit_blocked.connect(blocked.append)
        viewer.point_prompted.connect(lambda x, y, lbl: points.append((x, y, lbl)))
        assert viewer._mask_u8 is not None
        mask_before = viewer._mask_u8.copy()
        viewer.set_tool_mode("brush")
        viewer.mousePressEvent(
            _mouse_ev(
                QEvent.Type.MouseButtonPress,
                QPointF(60.0, 90.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
        )
        assert np.array_equal(viewer._mask_u8, mask_before)
        assert blocked and "locked" in blocked[-1].lower()
        viewer.set_tool_mode("point")
        viewer.mousePressEvent(
            _mouse_ev(
                QEvent.Type.MouseButtonPress,
                QPointF(60.0, 90.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
            )
        )
        viewer.mouseReleaseEvent(
            _mouse_ev(
                QEvent.Type.MouseButtonRelease,
                QPointF(60.0, 90.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
            )
        )
        assert points == []
        assert viewer.last_locked_block_message is not None
        assert "locked" in viewer.last_locked_block_message.lower()
    finally:
        viewer.close()


# -- Timeline badge ---------------------------------------------------------------


def test_timeline_active_layer_badge() -> None:
    _ensure_app()
    bar = TimelineWidget()
    try:
        bar.set_active_layer("Person A", (55, 160, 255))
        assert "Person A" in bar.active_layer_badge.text()
        assert "#37a0ff" in bar.active_layer_badge.styleSheet()
        assert bar.active_layer_name() == "Person A"
        bar.set_active_layer("Subject 2", (80, 220, 120))
        assert "Subject 2" in bar.active_layer_badge.text()
        assert "#50dc78" in bar.active_layer_badge.styleSheet()
    finally:
        bar.close()


# -- ExportDialog scope wiring ------------------------------------------------------


def _export_info(tmp_path: Path) -> dict[str, object]:
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"src")
    return {
        "path": str(src),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
        "avg_frame_rate": "24/1",
    }


def test_export_dialog_layer_scope_and_refine_all(tmp_path: Path) -> None:
    _ensure_app()
    refine_calls: list[bool] = []
    dlg = ExportDialog(
        _export_info(tmp_path),
        default_dir=tmp_path / "exports",
        active_obj_id=2,
        visible_obj_ids=(1, 2),
        refine_all_layers_handler=lambda: refine_calls.append(True),
    )
    try:
        texts = [dlg.layer_scope_combo.itemText(i) for i in range(dlg.layer_scope_combo.count())]
        assert texts == ["Active Layer", "Combined (Visible)", "Separate per Visible Layer"]
        assert dlg.selected_layer_scope() == "active"
        assert dlg.target_obj_ids() == ()

        dlg.refine_all_layers_btn.click()
        assert refine_calls == [True]
        assert dlg.refine_all_requested is True

        dlg.layer_scope_combo.setCurrentIndex(dlg.layer_scope_combo.findData("combined"))
        assert dlg.selected_layer_scope() == "combined"
        assert dlg.target_obj_ids() == (1, 2)

        dlg.layer_scope_combo.setCurrentIndex(dlg.layer_scope_combo.findData("separate"))
        assert dlg.try_accept() is True
        assert dlg.request is not None
        assert dlg.request.layer_scope == "separate"
        assert dlg.request.target_obj_ids == (1, 2)
        assert dlg.request.active_obj_id == 2
    finally:
        dlg.close()

    queued: list[dict[str, object]] = []

    def _queue(params: dict[str, object]) -> bool:
        queued.append(params)
        return True

    dlg2 = ExportDialog(
        _export_info(tmp_path),
        default_dir=tmp_path / "exports",
        project_path=tmp_path / "proj.vmt.json",
        add_to_queue_handler=_queue,
        default_layer_scope="combined",
        visible_obj_ids=(1, 3),
    )
    try:
        assert dlg2.selected_layer_scope() == "combined"
        dlg2._on_add_to_queue()
        assert queued and queued[0]["layer_scope"] == "combined"
        assert queued[0]["target_obj_ids"] == [1, 3]
    finally:
        dlg2.close()


# -- MainWindow wiring: persistence, delete cleanup, locked block ------------------


def test_mainwindow_layers_persist_in_project_and_delete_cleans_store(
    stridit_data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_app()
    win = _make_win(stridit_data_dir)
    try:
        media = tmp_path / "clip.mp4"
        media.write_bytes(b"x" * 4096)
        win.current_source_info = {
            "path": str(media),
            "frame_count": 4,
            "display_w": W,
            "display_h": H,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
        }
        store = MaskStore(tmp_path / "session", width=64, height=48, chunk_size=4)
        win._mask_store = store
        m1 = np.zeros((48, 64), dtype=np.uint8)
        m1[:, :32] = 255
        m2 = np.zeros((48, 64), dtype=np.uint8)
        m2[:, 32:] = 255
        store.put_mask(0, m1, key_flag="locked", obj_id=1)
        store.put_mask(1, m2, key_flag="locked", obj_id=2)

        win.layers_panel.add_layer()
        assert win.layers_panel.rename_layer(2, "Person B") is True
        win.layers_panel.set_active_layer(2)
        assert win._active_obj_id == 2
        assert "Person B" in win.timeline_bar.active_layer_badge.text()

        proj = win.build_project()
        assert [layer.name for layer in proj.layers] == ["Subject 1", "Person B"]
        assert proj.active_obj_id == 2
        assert {lk.obj_id for lk in proj.locked_keys} == {1, 2}

        saved = tmp_path / "proj.vmt.json"
        win.save_project_file(saved)
        loaded = load_project(saved)
        assert loaded.active_obj_id == 2
        assert [layer.name for layer in loaded.layers] == ["Subject 1", "Person B"]

        # Restore into a reset single-layer window state.
        win._set_subject_layers((default_subject_layer(1),), 1, mark_dirty=False)
        win._apply_project_data(loaded)
        assert win._active_obj_id == 2
        assert [layer.name for layer in win._subject_layers] == ["Subject 1", "Person B"]
        assert store.get_mask(1, obj_id=2) is not None
        assert "Person B" in win.timeline_bar.active_layer_badge.text()

        # Deleting the active layer via the panel removes its stored masks.
        monkeypatch.setattr("stridit.app.layers_panel.show_confirm", lambda *a, **k: True)
        win.layers_panel.delete_btn.click()
        _ensure_app().processEvents()
        assert [layer.obj_id for layer in win._subject_layers] == [1]
        assert win._active_obj_id == 1
        assert store.get_mask(1, obj_id=2) is None
        assert store.list_states(obj_id=2) == {}
    finally:
        win.close()


def test_mainwindow_locked_layer_blocks_brush_and_point(
    stridit_data_dir: Path,
) -> None:
    _ensure_app()
    win = _make_win(stridit_data_dir)
    try:
        store = _open_fake_clip(win)
        win.viewer_panel.resize(W, H)
        win.viewer_panel.show()
        img = QImage(W, H, QImage.Format.Format_RGB888)
        img.fill(100)
        win._on_tool_selected("brush")
        win.viewer_panel.set_frame(0, img)
        mask_before = win.viewer_panel._mask_u8

        win.layers_panel.lock_buttons[1].click()
        assert win._subject_layers[0].locked is True
        undo_before = win._undo_stack.undo_count

        _brush_stroke(win, 60.0, 100.0)
        assert win._undo_stack.undo_count == undo_before
        assert "locked" in win.statusBar().currentMessage().lower()
        if mask_before is None:
            assert win.viewer_panel._mask_u8 is None
        else:
            assert win.viewer_panel._mask_u8 is not None
            assert np.array_equal(win.viewer_panel._mask_u8, mask_before)

        win._on_point_prompted(40.0, 40.0, 1)  # controller-level guard too
        assert win._undo_stack.undo_count == undo_before
        assert 0 not in win._frame_prompts
        assert store.get_mask(0, obj_id=1) is None
    finally:
        win.close()


def test_cross_layer_ctrl_z_via_ui_never_corrupts_other_subject(
    stridit_data_dir: Path,
) -> None:
    _ensure_app()
    win = _make_win(stridit_data_dir)
    try:
        store = _open_fake_clip(win)
        assert (store.height, store.width) == (H, W)
        win.viewer_panel.resize(W, H)
        win.viewer_panel.show()

        seed = np.full((H, W), 100, dtype=np.uint8)
        store.put_mask(0, np.zeros((H, W), dtype=np.uint8), key_flag="locked", obj_id=1, force=True)
        store.put_alpha(0, seed, obj_id=1)

        win.layers_panel.add_layer()  # active = 2
        store.put_mask(0, np.zeros((H, W), dtype=np.uint8), key_flag="locked", obj_id=2, force=True)
        store.put_alpha(0, seed.copy(), obj_id=2)

        img = QImage(W, H, QImage.Format.Format_RGB888)
        img.fill(80)
        win.viewer_panel.set_frame(0, img, mask_u8=seed.copy())
        win._refresh_viewer_layers_current()
        win._on_tool_selected("brush")
        win.tools_panel.set_brush_size(28)

        _brush_stroke(win, 50.0, 90.0)  # paint subject 2 (left)
        _ensure_app().processEvents()
        a2 = store.get_alpha(0, obj_id=2)
        a1 = store.get_alpha(0, obj_id=1)
        assert a2 is not None and a1 is not None
        assert int(np.count_nonzero(a2[:, :160] == 255)) > 0
        assert int(a1[120, 70]) == 100  # subject 1 untouched

        win.layers_panel.set_active_layer(1)
        win._refresh_viewer_layers_current()
        _brush_stroke(win, 210.0, 250.0)  # paint subject 1 (right)
        _ensure_app().processEvents()
        a1 = store.get_alpha(0, obj_id=1)
        a2 = store.get_alpha(0, obj_id=2)
        assert a1 is not None and a2 is not None
        assert int(np.count_nonzero(a1[:, 180:] == 255)) > 0
        assert int(a2[120, 230]) == 100  # subject 2 untouched on right

        win.undo_action.trigger()  # Ctrl+Z: newest edit = subject 1 brush
        a1 = store.get_alpha(0, obj_id=1)
        a2 = store.get_alpha(0, obj_id=2)
        assert a1 is not None and int(a1[120, 230]) == 100
        assert a2 is not None and int(np.count_nonzero(a2[:, :160] == 255)) > 0

        win.undo_action.trigger()  # cross-layer: subject 2 edit undone while on layer 1
        a2 = store.get_alpha(0, obj_id=2)
        a1 = store.get_alpha(0, obj_id=1)
        assert a2 is not None and int(a2[120, 70]) == 100
        assert a1 is not None and int(a1[120, 230]) == 100

        win.redo_action.trigger()  # redoes subject 2 only
        a2 = store.get_alpha(0, obj_id=2)
        a1 = store.get_alpha(0, obj_id=1)
        assert a2 is not None and int(np.count_nonzero(a2[:, :160] == 255)) > 0
        assert a1 is not None and int(a1[120, 230]) == 100
    finally:
        win.close()


# -- Boundaries ---------------------------------------------------------------------


def test_layers_panel_boundaries_and_identity() -> None:
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "src" / "stridit" / "app" / "layers_panel.py").read_text(encoding="utf-8")
    for forbidden in ("stridit.workers", "import torch", "import sam2", "import edgetam"):
        assert forbidden not in source
    assert '"VMT"' not in source  # app name only via core.identity (P-17)


def test_delete_layer_purges_undo_and_dirty_matte_isolation(
    stridit_data_dir: Path, tmp_path: Path
) -> None:
    _ensure_app()
    from stridit.app.main_window import MainWindow
    from stridit.core.config import AppConfig
    from stridit.core.hardware import GpuInfo, HardwareReport
    from stridit.pipeline.mask_store import MaskStore

    hw = HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3500,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=100.0,
        power_source="ac",
    )
    win = MainWindow(
        config=AppConfig(),
        hardware_report=hw,
        show_error_dialogs=False,
        enable_prewarm=False,
    )
    try:
        store = MaskStore(tmp_path / "sess", width=64, height=64)
        win._mask_store = store
        win.current_source_info = {"path": str(tmp_path / "clip.mp4"), "frame_count": 4}
        win.playback.configure(4, 24.0)
        win.layers_panel.add_layer()  # obj_id=2 active
        m1 = np.full((64, 64), 255, dtype=np.uint8)
        store.put_mask(0, m1, key_flag="ai", obj_id=1)
        store.put_mask(0, m1, key_flag="ai", obj_id=2)

        # Edit layer 2, then delete layer 2, then press undo: no crash, no zombie obj_id=2.
        win._on_brush_stroke_started()
        edited = np.zeros((64, 64), dtype=np.uint8)
        win._on_brush_stroke_finished(edited, (0, 0, 16, 16))
        assert (2, 0) in win._dirty_matte_frames
        assert (1, 0) not in win._dirty_matte_frames

        win.layers_panel.delete_layer(2)
        assert (2, 0) not in win._dirty_matte_frames
        assert win.undo_edit() is False
        assert store.get_mask(0, obj_id=2) is None
        assert store.get_mask(0, obj_id=1) is not None
    finally:
        win.close()


def test_export_dialog_separate_scales_estimate_and_sets_tooltip(tmp_path: Path) -> None:
    _ensure_app()
    from stridit.app.export_dialog import ExportDialog

    info = {
        "path": str(tmp_path / "clip.mp4"),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
        "avg_frame_rate": "24/1",
    }
    dlg = ExportDialog(
        info,
        default_preset="prores422hq_gray",
        visible_obj_ids=(1, 2, 3),
    )
    try:
        assert dlg.dest_edit.toolTip() == dlg.dest_edit.text()
        active_text = dlg.estimate_label.text()
        sep_idx = dlg.layer_scope_combo.findData("separate")
        assert sep_idx >= 0
        dlg.layer_scope_combo.setCurrentIndex(sep_idx)
        sep_text = dlg.estimate_label.text()
        assert "3 layers" in sep_text
        assert sep_text != active_text
    finally:
        dlg.close()
