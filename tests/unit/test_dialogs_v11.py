"""Unit tests for StridIt v1.1 Wave 3 dialog unification and bug fixes."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from vmt.app.export_dialog import ExportDialog
from vmt.app.first_run_dialog import FirstRunDialog
from vmt.app.model_manager_dialog import ModelManagerDialog
from vmt.app.shortcuts_dialog import SHORTCUT_ENTRIES, ShortcutsDialog
from vmt.core.config import AppConfig


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_export_dialog_disables_alpha_and_defringe_for_grayscale_presets(tmp_path: Path) -> None:
    _ensure_app()
    info = {
        "path": str(tmp_path / "clip.mp4"),
        "display_w": 1280,
        "display_h": 720,
        "frame_count": 24,
        "r_frame_rate": "24/1",
    }
    dlg = ExportDialog(info, default_dir=tmp_path / "exports", reserve_bytes=0)
    try:
        # Default preset is prores422hq_gray (grayscale matte) -> disabled
        assert not dlg.alpha_mode_combo.isEnabled()
        assert not dlg.defringe_check.isEnabled()

        # Switch to exr_rgba_sequence -> enabled
        rgba_idx = dlg.preset_combo.findData("exr_rgba_sequence")
        assert rgba_idx >= 0
        dlg.preset_combo.setCurrentIndex(rgba_idx)
        assert dlg.alpha_mode_combo.isEnabled()
        assert dlg.defringe_check.isEnabled()
    finally:
        dlg.close()


def test_export_dialog_try_accept_multiplies_disk_check_by_layer_mult(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_app()
    info = {
        "path": str(tmp_path / "clip.mp4"),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
    }
    checked_bytes: list[int] = []

    class _SpaceOk:
        warning = False
        free_bytes = 10**12
        required_bytes = 0

    def _capture_check(path: Path, est_bytes: int, *, reserve_bytes: int = 0) -> _SpaceOk:
        checked_bytes.append(est_bytes)
        return _SpaceOk()

    monkeypatch.setattr("vmt.app.export_dialog.check_free_space", _capture_check)

    dlg = ExportDialog(
        info,
        default_dir=tmp_path / "exports",
        reserve_bytes=0,
        visible_obj_ids=(1, 2, 3),
        default_layer_scope="separate",
    )
    try:
        checked_bytes.clear()
        assert dlg.try_accept() is True
        assert len(checked_bytes) == 1
        sep_bytes = checked_bytes[0]
    finally:
        dlg.close()

    dlg_single = ExportDialog(
        info,
        default_dir=tmp_path / "exports",
        reserve_bytes=0,
        visible_obj_ids=(1, 2, 3),
        default_layer_scope="active",
    )
    try:
        checked_bytes.clear()
        assert dlg_single.try_accept() is True
        assert len(checked_bytes) == 1
        assert sep_bytes == checked_bytes[0] * 3
    finally:
        dlg_single.close()


def test_model_manager_locate_folder_updates_config_and_close_cancels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_app()
    new_dir = tmp_path / "custom_models"
    new_dir.mkdir()
    callbacks: list[str] = []

    dlg = ModelManagerDialog(
        config=AppConfig(),
        on_models_dir_changed=callbacks.append,
        verify_on_open=False,
    )
    monkeypatch.setattr(
        "vmt.app.model_manager_dialog.QFileDialog.getExistingDirectory",
        lambda *_a, **_kw: str(new_dir),
    )
    dlg._on_locate_folder()
    assert dlg._config.models_dir == str(new_dir)
    assert callbacks == [str(new_dir)]

    # Verify closeEvent sets cancel event cleanly
    cancel_ev = threading.Event()
    dlg._cancel_event = cancel_ev
    dlg.close()
    assert cancel_ev.is_set()


def test_first_run_download_callback_and_shortcuts_live_filter() -> None:
    _ensure_app()
    called: list[bool] = []
    fr = FirstRunDialog(config=AppConfig(), on_download_models=lambda: called.append(True))
    fr._on_download_clicked()
    assert called == [True]
    fr.close()

    sd = ShortcutsDialog()
    assert sd.table.rowCount() == len(SHORTCUT_ENTRIES)
    sd.search_edit.setText("magenta")
    sd.search_edit.setText("Ctrl+R")
    assert 0 < sd.table.rowCount() < len(SHORTCUT_ENTRIES)
    sd.search_edit.setText("")
    assert sd.table.rowCount() == len(SHORTCUT_ENTRIES)
    sd.close()


def test_zero_stock_qmessagebox_calls_in_app() -> None:
    repo = Path(__file__).resolve().parents[2]
    app_root = repo / "src" / "vmt" / "app"
    hits: list[str] = []
    for py_file in sorted(app_root.rglob("*.py")):
        if py_file.name == "dialogs_base.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        if "QMessageBox" in text:
            hits.append(str(py_file.relative_to(repo)))
    assert hits == [], f"Stock QMessageBox found in: {hits}"
