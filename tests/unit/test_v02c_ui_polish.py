"""Unit tests for v0.2-C UI polish: flicker markers, flagged nav, Ultra cap, & Models UI."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from vmt.app.main_window import MainWindow
from vmt.app.model_manager_dialog import ModelManagerDialog
from vmt.app.settings_dialog import SettingsDialog
from vmt.core.config import AppConfig
from vmt.core.hardware import HardwareReport
from vmt.core.identity import APP_VERSION
from vmt.core.workspace import WorkspaceManager
from vmt.pipeline.metrics import detect_area_jump_frames


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_detect_area_jump_frames_flags_over_20_percent() -> None:
    areas = {0: 1000, 1: 1050, 2: 500, 3: 510, 4: 1100}
    flagged = detect_area_jump_frames(areas, threshold=0.20)
    assert flagged == [2, 4]


def test_settings_dialog_caps_ultra_when_matanyone2_selected(vmt_data_dir: Path) -> None:
    _ensure_app()
    hw = HardwareReport(
        gpus=(),
        driver_version=None,
        driver_meets_minimum=False,
        selected_gpu_index=None,
        data_root_free_gb=50.0,
        power_source="ac",
    )
    cfg = AppConfig(matting_engine="matanyone_e", matting_budget_mp=2.07)
    dlg = SettingsDialog(config=cfg, hardware=hw, data_root=vmt_data_dir)
    assert dlg.detail_combo.currentIndex() == 2
    dlg.engine_combo.setCurrentIndex(1)  # switch to MatAnyone 2 fallback
    res = dlg.result_config()
    assert res.matting_engine == "matanyone2"
    assert res.matting_budget_mp == 0.94


def test_mainwindow_flagged_navigation_and_model_manager_open_folder(vmt_data_dir: Path) -> None:
    app = _ensure_app()
    assert APP_VERSION == "0.2.0"
    ws = WorkspaceManager(data_root=vmt_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False, enable_prewarm=False)
    try:
        win.playback.configure(100, 24.0)
        win.timeline_bar.configure(100, 24.0)
        win._flagged_frames = [12, 45, 78]
        win.timeline_bar.strip.set_flagged_frames(win._flagged_frames)

        win.playback.set_current_frame(0, emit=False)
        assert win.jump_next_flagged_frame() == 12
        assert win.jump_next_flagged_frame() == 45
        assert win.jump_prev_flagged_frame() == 12
        assert win.jump_prev_flagged_frame() == 78

        dlg = ModelManagerDialog(config=win.config, verify_on_open=False, parent=win)
        assert dlg.open_folder_btn.text() == "Open Models Folder"
        names = {s.name for s in dlg.statuses}
        assert {"edgetam", "matanyone_e", "matanyone2"}.issubset(names)
    finally:
        win.close()
        app.processEvents()
