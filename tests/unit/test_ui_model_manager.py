"""Unit tests for M7-04 Explorer walkthrough fixes (diagnostics, settings, model UI, shortcuts)."""

from __future__ import annotations

import importlib.metadata
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QGroupBox

from stridit.app.main_window import MainWindow
from stridit.app.model_manager_dialog import ModelManagerDialog
from stridit.app.settings_dialog import SettingsDialog
from stridit.core.config import AppConfig
from stridit.core.diagnostics import _pkg_version, sanitize_log_text
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.models import ModelStatus


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_hw() -> HardwareReport:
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
        data_root_free_gb=100.0,
        power_source="ac",
    )


def test_diagnostics_redacts_d_drive_and_tracebacks() -> None:
    raw = (
        "Traceback (most recent call last):\n"
        '  File "D:\\User-Vihaan\\Desktop\\Masking tool\\src\\vmt\\app\\main_window.py", line 10\n'
        "Opened C:\\Users\\alice\\Videos\\secret.mp4 and D:\\Clips\\raw_shot.mov\n"
        "Cache at .stridit_dev\\tmp\\work\n"
    )
    clean = sanitize_log_text(raw, include_media_paths=False)
    assert "Vihaan" not in clean
    assert "alice" not in clean
    assert "secret.mp4" not in clean
    assert "raw_shot.mov" not in clean
    assert 'File "<REDACTED_PATH>"' in clean
    assert "D:\\Video Masking" not in clean


def test_diagnostics_pkg_version_fallback_without_dist_info(monkeypatch: Any) -> None:
    def _raise_not_found(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", _raise_not_found)
    pyside_ver = _pkg_version("PySide6")
    av_ver = _pkg_version("av")
    assert pyside_ver != "not installed"
    assert av_ver != "not installed"
    # Reading torch version must never import torch into the UI process
    torch_before = "torch" in sys.modules
    _ = _pkg_version("torch")
    if not torch_before:
        assert "torch" not in sys.modules


def test_settings_dialog_storage_paths_title_no_mnemonic(tmp_path: Path) -> None:
    _qapp()
    from stridit.app.ui.primitives import SectionDivider

    dlg = SettingsDialog(config=AppConfig(), hardware=_make_hw(), data_root=tmp_path)
    try:
        assert dlg.findChildren(QGroupBox) == []
        titles = [sd.title_label.text() for sd in dlg.findChildren(SectionDivider)]
        assert "STORAGE PATHS" in titles
        assert "STORAGE & PATHS" not in titles
    finally:
        dlg.close()


def test_model_manager_disables_button_for_verified_weights(
    tmp_path: Path, stridit_data_dir: Path, monkeypatch: Any
) -> None:
    _qapp()
    fake_statuses = [
        ModelStatus(
            name="edgetam",
            filename="edgetam.pt",
            expected_sha256="A" * 64,
            resolved_path=tmp_path / "edgetam.pt",
            state="verified",
            size_bytes=56116523,
            detail="SHA-256 verified.",
        ),
        ModelStatus(
            name="matanyone_e",
            filename="matanyone_e.pth",
            expected_sha256="B" * 64,
            resolved_path=None,
            state="missing",
            size_bytes=0,
            detail="Missing.",
        ),
    ]
    monkeypatch.setattr(
        "stridit.app.model_manager_dialog.inspect_all_models",
        lambda verify_hash=True: fake_statuses,
    )
    dlg = ModelManagerDialog(
        config=AppConfig(),
        verify_on_open=False,
    )
    try:
        assert (stridit_data_dir.resolve() / "models").is_dir()
        assert dlg.download_buttons["edgetam"].text() == "Verified"
        assert not dlg.download_buttons["edgetam"].isEnabled()
        assert dlg.download_buttons["matanyone_e"].text() == "Download / Resume"
        assert dlg.download_buttons["matanyone_e"].isEnabled()
        assert dlg.download_progress.isTextVisible() is False
        dlg._on_download_progress("edgetam", 15 * 1024**2, 100 * 1024**2)
        status_txt = dlg.download_status_label.text()
        assert "Subject Tracker (EdgeTAM)" in status_txt
        assert "Downloading edgetam" not in status_txt
        assert "15%" in status_txt
    finally:
        dlg.close()


def test_main_window_shortcuts_complete_and_no_collisions() -> None:
    _qapp()
    win = MainWindow(config=AppConfig(), hardware_report=_make_hw(), show_error_dialogs=False)
    try:
        seen: dict[str, str] = {}
        for act in win.findChildren(QAction):
            for seq in act.shortcuts():
                key = seq.toString()
                if key:
                    assert key not in seen, (
                        f"Duplicate shortcut {key!r}: {seen[key]} vs {act.text()}"
                    )
                    seen[key] = f"QAction({act.text()})"
        for sc in win._shortcuts:  # noqa: SLF001
            key = sc.key().toString()
            if key:
                assert key not in seen, f"Duplicate shortcut {key!r}: {seen[key]} vs QShortcut"
                seen[key] = f"QShortcut({key})"

        for required in (
            "Ctrl+,",
            "Ctrl+=",
            "Ctrl++",
            "Ctrl+-",
            "Ctrl+0",
            "Ctrl+O",
            "Ctrl+S",
            "Ctrl+Shift+S",
            "Ctrl+E",
            "Ctrl+Z",
            "Ctrl+Y",
            "F1",
            "?",
            "T",
            "Shift+T",
            "B",
            "E",
            "M",
            "I",
            "O",
            "Space",
            "J",
            "K",
            "L",
            ",",
            ".",
        ):
            assert required in seen, f"Missing required shortcut {required!r}"
    finally:
        win.close()
