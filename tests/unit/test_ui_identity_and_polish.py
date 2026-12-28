"""Unit tests for v0.2-C UI polish: flicker markers, flagged nav, Ultra cap, & Models UI."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.app.model_manager_dialog import ModelManagerDialog
from stridit.app.settings_dialog import SettingsDialog
from stridit.core.config import AppConfig
from stridit.core.hardware import HardwareReport
from stridit.core.identity import APP_VERSION
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.metrics import detect_area_jump_frames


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


def test_settings_dialog_preserves_ultra_207_mp(stridit_data_dir: Path) -> None:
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
    dlg = SettingsDialog(config=cfg, hardware=hw, data_root=stridit_data_dir)
    assert dlg.detail_combo.currentIndex() == 2
    res = dlg.result_config()
    assert res.matting_engine == "matanyone_e"
    assert res.matting_budget_mp == 2.07


def test_mainwindow_flagged_navigation_and_model_manager_open_folder(
    stridit_data_dir: Path,
) -> None:
    app = _ensure_app()
    assert APP_VERSION == "1.2.1"
    ws = WorkspaceManager(data_root=stridit_data_dir)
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
        assert {"edgetam", "matanyone_e"} == names
    finally:
        win.close()
        app.processEvents()
