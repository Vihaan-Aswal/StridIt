"""Unit tests for M6 Batch 1 packaging, offline resolution, and licenses (D-13, FR-Y03, T-I04)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

from stridit.core.errors import FfmpegError, ModelMissingError
from stridit.core.identity import (
    APP_NAME,
    APP_VERSION,
    DATA_DIR_ENV_VAR,
    FFMPEG_DIR_ENV_VAR,
    NON_COMMERCIAL_NOTICE,
)
from stridit.core.licenses import (
    COMPONENTS,
    build_third_party_licenses_text,
    resolve_licenses_dir,
)
from stridit.core.models import resolve_model_path, verify_model_weights
from stridit.core.supervisor import build_worker_command
from stridit.pipeline import ffmpeg_utils


def test_build_worker_command_dev_vs_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert build_worker_command("tracker") == [sys.executable, "-m", "stridit.workers", "tracker"]

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert build_worker_command("tracker") == [sys.executable, "--worker-role", "tracker"]
    assert build_worker_command("matting") == [sys.executable, "--worker-role", "matting"]


def test_find_executable_env_and_frozen_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"

    # 1. Explicit STRIDIT_FFMPEG_DIR override wins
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
    with pytest.raises(FfmpegError):
        ffmpeg_utils.find_executable("ffmpeg")


def test_offline_model_resolution_flat_and_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "stridit_data"
    models_dir = data_dir / "models"
    models_dir.mkdir(parents=True)
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(data_dir))
    monkeypatch.delenv("STRIDIT_EDGETAM_CKPT", raising=False)
    monkeypatch.delenv("STRIDIT_MATANYONE_E_CKPT", raising=False)

    # Flat layout under <STRIDIT_DATA_DIR>/models/edgetam.pt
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
        "MatAnyone-E",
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
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "stridit_data"))

    from PySide6.QtWidgets import QApplication

    from stridit.app.about_dialog import AboutDialog
    from stridit.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    dlg = AboutDialog()
    try:
        assert APP_NAME in dlg.windowTitle()
        body = dlg.licenses_view.toPlainText()
        assert NON_COMMERCIAL_NOTICE in body
        assert "MatAnyone-E" in body
        assert "EdgeTAM" in body
    finally:
        dlg.close()

    win = MainWindow(show_error_dialogs=False)
    try:
        assert hasattr(win, "about_action")
        assert APP_NAME in win.about_action.text()
    finally:
        win.close()


def test_generate_assets_writes_multires_swiss_cutout_ico(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util
    import struct

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QByteArray
    from PySide6.QtGui import QIcon
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWidgets import QApplication

    from stridit.app.ui.icons import APP_ICON_SIZES, APP_ICON_SVG, build_app_icon

    QApplication.instance() or QApplication([])

    assert 'viewBox="0 0 64 64"' in APP_ICON_SVG
    assert "M 24 13 H 49 L 41 21 H 27 L 22.5 25.5 L 34 37 H 23 L 15 29 V 22 Z" in APP_ICON_SVG
    assert "M 40 51 H 15 L 23 43 H 37 L 41.5 38.5 L 30 27 H 41 L 49 35 V 42 Z" in APP_ICON_SVG
    assert QSvgRenderer(QByteArray(APP_ICON_SVG.encode("utf-8"))).isValid()

    app_icon = build_app_icon()
    assert {(s.width(), s.height()) for s in app_icon.availableSizes()} >= {
        (px, px) for px in APP_ICON_SIZES
    }

    gen_path = Path(__file__).resolve().parents[2] / "packaging" / "generate_assets.py"
    spec = importlib.util.spec_from_file_location("vmt_generate_assets", gen_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ico_path = tmp_path / "stridit.ico"
    mod.write_ico(ico_path)
    raw = ico_path.read_bytes()
    reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
    assert (reserved, ico_type, count) == (0, 1, len(APP_ICON_SIZES))

    for idx, expected_px in enumerate(APP_ICON_SIZES):
        w, h, _colors, _res, planes, bpp, size, offset = struct.unpack_from(
            "<BBBBHHII", raw, 6 + idx * 16
        )
        expected_dim = 0 if expected_px >= 256 else expected_px
        assert (w, h, planes, bpp) == (expected_dim, expected_dim, 1, 32)
        if expected_px >= 256:
            assert raw[offset : offset + 8] == b"\x89PNG\r\n\x1a\n"
        else:
            # 32-bit DIB BITMAPINFOHEADER for instant native Win32 shell icon loading
            bi_size, bi_w, bi_h, bi_planes, bi_bpp = struct.unpack_from("<IiiHH", raw, offset)
            assert (bi_size, bi_w, bi_h, bi_planes, bi_bpp) == (
                40,
                expected_px,
                expected_px * 2,
                1,
                32,
            )
        assert size > 0

    sidebar_bmp, small_bmp = mod.write_wizard_images(tmp_path)
    assert sidebar_bmp.is_file() and small_bmp.is_file()
    sb_img = QIcon(str(sidebar_bmp)).pixmap(328, 628)
    sm_img = QIcon(str(small_bmp)).pixmap(110, 110)
    assert not sb_img.isNull() and not sm_img.isNull()

    # Regression guard: verify title, subtitle, and version text bands contain real
    # anti-aliased glyph strokes (not empty or sharp-cornered missing-glyph tofu boxes).
    from PySide6.QtGui import QImage

    sb_qimg = QImage(str(sidebar_bmp))
    for label, y0, y1, min_bright in (
        ("title", 322, 368, 100),
        ("subtitle", 370, 398, 40),
        ("version", 582, 606, 10),
    ):
        bright = 0
        aa_blend = 0
        for y in range(y0, y1):
            for x in range(16, 312):
                c = sb_qimg.pixelColor(x, y)
                lum = (c.red() + c.green() + c.blue()) // 3
                if lum >= 100:
                    bright += 1
                elif 36 <= lum < 100:
                    aa_blend += 1
        assert bright >= min_bright, (
            f"Sidebar {label} band has too few foreground pixels ({bright})"
        )
        assert aa_blend > 20, f"Sidebar {label} band lacks anti-aliased glyph strokes ({aa_blend})"

    loaded = QIcon(str(ico_path))
    assert not loaded.isNull()


def test_release_metadata_and_installer_searchability() -> None:
    from stridit.core.identity import APP_USER_MODEL_ID, APP_VERSION

    repo_root = Path(__file__).resolve().parents[2]
    ver_info = (repo_root / "packaging" / "version_info.txt").read_text(encoding="utf-8")
    assert f'StringStruct("FileVersion", "{APP_VERSION}")' in ver_info
    assert f'StringStruct("ProductVersion", "{APP_VERSION}")' in ver_info
    assert 'StringStruct("OriginalFilename", "StridIt.exe")' in ver_info

    spec_text = (repo_root / "packaging" / "stridit.spec").read_text(encoding="utf-8")
    assert "version_info.txt" in spec_text

    iss_text = (repo_root / "packaging" / "stridit_installer.iss").read_text(encoding="utf-8")
    assert f'AppUserModelID: "{APP_USER_MODEL_ID}"' in iss_text
    assert r"Software\Microsoft\Windows\CurrentVersion\App Paths\StridIt.exe" in iss_text
    assert r"Software\Classes\.stridit" in iss_text
    assert r"Software\Classes\.json" not in iss_text
    assert "WizardStyle=modern dark" in iss_text
    assert "WizardImageFile=" in iss_text
    assert "WizardSmallImageFile=" in iss_text
    assert 'DestDir: "{app}"; Flags: onlyifdoesntexist' not in iss_text
    assert 'ValueName: "ModelsDir"' not in iss_text
    assert "False,\n    'data'" in iss_text or "'data'\n  );" in iss_text
    assert 'Name: "{code:GetDataDir}"; Flags: uninsneveruninstall' in iss_text
    code_idx = iss_text.index("[Code]")
    code_section = iss_text[code_idx:]
    assert "PrivilegesRequired=lowest" in iss_text
    assert "PrivilegesRequiredOverridesAllowed" not in iss_text
    assert "DelTree(DataDir, True, True, True)" not in iss_text
    assert "RemoveDir(DataDir)" in iss_text
    assert "NextButtonClick" in code_section
    assert "{app}" not in code_section.lower()
    assert "WizardDirValue" in code_section
    assert "CurPageChanged" in code_section
