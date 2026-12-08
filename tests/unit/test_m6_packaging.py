"""Unit tests for M6 Batch 1 packaging, offline resolution, and licenses (D-13, FR-Y03, T-I04)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from vmt.core.errors import FfmpegError, ModelMissingError
from vmt.core.identity import (
    APP_NAME,
    APP_VERSION,
    DATA_DIR_ENV_VAR,
    FFMPEG_DIR_ENV_VAR,
    NON_COMMERCIAL_NOTICE,
)
from vmt.core.licenses import (
    COMPONENTS,
    build_third_party_licenses_text,
    resolve_licenses_dir,
)
from vmt.core.models import resolve_model_path, verify_model_weights
from vmt.core.supervisor import build_worker_command
from vmt.pipeline import ffmpeg_utils


def test_build_worker_command_dev_vs_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert build_worker_command("tracker") == [sys.executable, "-m", "vmt.workers", "tracker"]

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert build_worker_command("tracker") == [sys.executable, "--worker-role", "tracker"]
    assert build_worker_command("matting") == [sys.executable, "--worker-role", "matting"]


def test_find_executable_env_and_frozen_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"

    # 1. Explicit VMT_FFMPEG_DIR override wins
    env_bin = tmp_path / "env_bin"
    env_bin.mkdir()
    env_ffmpeg = env_bin / exe_name
    env_ffmpeg.write_bytes(b"stub")
    monkeypatch.setenv(FFMPEG_DIR_ENV_VAR, str(env_bin))
    assert Path(ffmpeg_utils.find_executable("ffmpeg")) == env_ffmpeg

    # 2. Frozen bundle bin/ resolves without PATH
    monkeypatch.delenv(FFMPEG_DIR_ENV_VAR, raising=False)
    frozen_dir = tmp_path / "dist"
    frozen_bin = frozen_dir / "bin"
    frozen_bin.mkdir(parents=True)
    frozen_ffmpeg = frozen_bin / exe_name
    frozen_ffmpeg.write_bytes(b"stub")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(frozen_dir / "VMT.exe"))
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert Path(ffmpeg_utils.find_executable("ffmpeg")) == frozen_ffmpeg

    # 3. Missing everywhere raises FfmpegError
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(ffmpeg_utils, "DEV_FFMPEG_BIN_DIR", tmp_path / "nonexistent")
    with pytest.raises(FfmpegError):
        ffmpeg_utils.find_executable("ffmpeg")


def test_offline_model_resolution_flat_and_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "vmt_data"
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(data_dir))
    monkeypatch.delenv("VMT_EDGETAM_CKPT", raising=False)
    monkeypatch.delenv("VMT_MATANYONE2_CKPT", raising=False)

    # Flat layout under <VMT_DATA_DIR>/models/edgetam.pt
    fake_ckpt = models_dir / "edgetam.pt"
    fake_ckpt.write_bytes(b"corrupt-weights")
    assert resolve_model_path("edgetam") == fake_ckpt

    # Corrupt file raises ModelMissingError with friendly SHA-256 mismatch
    with pytest.raises(ModelMissingError, match="SHA-256 mismatch"):
        verify_model_weights("edgetam")


def test_third_party_licenses_complete_ti04() -> None:
    lic_dir = resolve_licenses_dir()
    assert lic_dir.is_dir()
    for comp in COMPONENTS:
        f = lic_dir / comp.license_file
        assert f.is_file(), f"Missing license file for {comp.name}: {f}"
        assert f.stat().st_size > 20, f"Empty license file for {comp.name}: {f}"

    text = build_third_party_licenses_text(licenses_dir=lic_dir)
    for required in (
        APP_NAME,
        APP_VERSION,
        NON_COMMERCIAL_NOTICE,
        "EdgeTAM",
        "MatAnyone 2",
        "S-Lab License 1.0",
        "PySide6",
        "PyAV",
        "FFmpeg",
        "PyTorch",
        "OpenCV",
        "NumPy",
    ):
        assert required in text, f"Expected {required!r} in THIRD_PARTY_LICENSES.txt"


def test_about_dialog_and_main_window_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "vmt_data"))

    from PySide6.QtWidgets import QApplication

    from vmt.app.about_dialog import AboutDialog
    from vmt.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    dlg = AboutDialog()
    try:
        assert APP_NAME in dlg.windowTitle()
        body = dlg.licenses_view.toPlainText()
        assert NON_COMMERCIAL_NOTICE in body
        assert "MatAnyone 2" in body
        assert "EdgeTAM" in body
    finally:
        dlg.close()

    win = MainWindow(show_error_dialogs=False)
    try:
        assert hasattr(win, "about_action")
        assert APP_NAME in win.about_action.text()
    finally:
        win.close()
