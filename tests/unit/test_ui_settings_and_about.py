"""Unit and offscreen UI tests for M6 Batch 2 (M6A-01, M6A-02, M6A-04, T-U08)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from stridit.core.config import AppConfig, ConfigValidationError, load_config, save_config
from stridit.core.diagnostics import collect_diagnostics_text, sanitize_log_text
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.identity import (
    APP_NAME,
    APP_VERSION,
    DATA_DIR_ENV_VAR,
    PORTABLE_CONFIG_FILENAME,
)
from stridit.core.models import MODEL_SPECS, ModelSpec, inspect_model_status
from stridit.core.paths import get_data_root, get_log_file_path, resolve_portable_data_root


def test_portable_config_resolution_and_env_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe_dir = tmp_path / "dist_app"
    exe_dir.mkdir()
    marker = exe_dir / PORTABLE_CONFIG_FILENAME

    # Relative data_root resolves against exe_dir
    marker.write_text(json.dumps({"data_root": "portable_data"}), encoding="utf-8")
    assert resolve_portable_data_root(exe_dir) == (exe_dir / "portable_data").resolve()

    # Absolute data_root resolves directly
    abs_target = (tmp_path / "d_drive_data").resolve()
    marker.write_text(json.dumps({"data_root": str(abs_target)}), encoding="utf-8")
    assert resolve_portable_data_root(exe_dir) == abs_target

    # When frozen without env override, get_data_root() uses portable.json
    from stridit.core.identity import LEGACY_DATA_DIR_ENV_VAR

    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(LEGACY_DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "app.exe"))
    assert get_data_root() == abs_target

    # STRIDIT_DATA_DIR env var takes precedence over portable.json
    env_override = (tmp_path / "env_override").resolve()
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(env_override))
    assert get_data_root() == env_override


def test_autosave_interval_config_validation_and_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg = AppConfig(autosave_interval_s=120, matting_budget_mp=0.94, refine_edges=True)
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.autosave_interval_s == 120
    assert loaded.matting_budget_mp == 0.94
    assert loaded.refine_edges is True

    cfg_path.write_text(json.dumps({"autosave_interval_s": 5}), encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_config(cfg_path)


def test_inspect_model_status_missing_corrupt_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"valid-test-weights-payload"
    good_sha = hashlib.sha256(payload).hexdigest().upper()
    monkeypatch.setitem(
        MODEL_SPECS,
        "testmodel",
        ModelSpec(
            name="testmodel",
            filename="test.bin",
            sha256=good_sha,
            env_var="VMT_TESTMODEL_CKPT",
            subdir="testmodel",
        ),
    )
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "data"))

    # Missing
    st_missing = inspect_model_status("testmodel")
    assert st_missing.state == "missing"

    # Corrupt
    ckpt = tmp_path / "data" / "models" / "testmodel" / "test.bin"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"corrupt-bytes")
    st_corrupt = inspect_model_status("testmodel")
    assert st_corrupt.state == "corrupt"
    assert "SHA-256 mismatch" in st_corrupt.detail

    # Verified
    ckpt.write_bytes(payload)
    st_ok = inspect_model_status("testmodel")
    assert st_ok.state == "verified"
    assert st_ok.size_bytes == len(payload)


def test_diagnostics_sanitization_tu08(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "data"))
    log_path = get_log_file_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "INFO Opened C:\\Users\\Alice\\Videos\\secret_clip.mp4\n"
        "INFO Saved project D:\\Work\\client_shot.vmt.json\n",
        encoding="utf-8",
    )

    hw = HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3600,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=50.0,
        power_source="ac",
    )
    text = collect_diagnostics_text(config=AppConfig(), hardware=hw, include_media_paths=False)
    assert APP_NAME in text
    assert APP_VERSION in text
    assert "NVIDIA GeForce GTX 1650 Ti" in text
    assert "610.91" in text
    assert "Alice" not in text
    assert "secret_clip.mp4" not in text
    assert "client_shot.vmt.json" not in text
    assert "<MEDIA_PATH>" in text

    # Opt-in keeps media filenames while still redacting user profile dir
    opt_in = sanitize_log_text(
        "C:\\Users\\Alice\\Videos\\secret_clip.mp4",
        include_media_paths=True,
    )
    assert "Alice" not in opt_in
    assert "secret_clip.mp4" in opt_in


def test_settings_model_manager_and_diagnostics_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "data"))

    from PySide6.QtWidgets import QApplication

    from stridit.app.main_window import MainWindow
    from stridit.app.model_manager_dialog import ModelManagerDialog
    from stridit.app.settings_dialog import SettingsDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    hw = HardwareReport(
        gpus=(),
        driver_version=None,
        driver_meets_minimum=False,
        selected_gpu_index=None,
        data_root_free_gb=25.0,
        power_source="ac",
    )
    dlg = SettingsDialog(
        config=AppConfig(keep_session_for_resume=True),
        hardware=hw,
        data_root=tmp_path / "data",
    )
    try:
        dlg.detail_combo.setCurrentIndex(1)
        dlg.autosave_spin.setValue(90)
        assert not hasattr(dlg, "keep_session_check")
        assert not hasattr(dlg, "models_dir_edit")
        updated = dlg.result_config()
        assert updated.matting_budget_mp == 0.94
        assert updated.autosave_interval_s == 90
        assert updated.keep_session_for_resume is True
        assert updated.models_dir is None
    finally:
        dlg.close()

    mm = ModelManagerDialog(config=AppConfig(), verify_on_open=False)
    try:
        assert len(mm.statuses) >= 2
    finally:
        mm.close()

    win = MainWindow(show_error_dialogs=False)
    try:
        assert hasattr(win, "settings_action")
        assert hasattr(win, "model_manager_action")
        assert hasattr(win, "copy_diagnostics_action")
        copied = win.copy_diagnostics_to_clipboard()
        assert APP_NAME in copied
        assert APP_VERSION in copied
    finally:
        win.close()
