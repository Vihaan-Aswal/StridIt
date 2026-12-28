"""Unit test for T-I01 portable onedir clean-removal verification (P-11, NFR-I1)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import winreg
from pathlib import Path

import pytest

from stridit.core.config import AppConfig, save_config
from stridit.core.identity import APP_NAME, DATA_DIR_ENV_VAR
from stridit.core.paths import write_registry_storage_prefs
from stridit.core.workspace import WorkspaceManager


def _reg_key_exists() -> bool:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, f"Software\\{APP_NAME}"):
            return True
    except FileNotFoundError:
        return False


def test_ti01_portable_clean_removal_leaves_zero_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-I01 (P-11): Removing portable folder + data leaves 0 files, 0 LOCALAPPDATA, 0 reg keys."""
    local_app = Path(os.environ.get("LOCALAPPDATA", "")) / APP_NAME
    local_app_existed_before = local_app.exists()
    reg_existed_before = _reg_key_exists()

    portable_dir = tmp_path / "stridit_portable_test"
    data_dir = portable_dir / "data"
    portable_dir.mkdir(parents=True, exist_ok=True)
    (portable_dir / "portable.json").write_text(json.dumps({"data_dir": "data"}), encoding="utf-8")

    # Simulate a bare frozen portable launch with no env data-dir override.
    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(portable_dir / "StridIt.exe"))

    # Simulate runtime config + session creation strictly inside portable data_dir
    save_config(AppConfig(), path=data_dir / "config.json")
    ws = WorkspaceManager(data_root=data_dir)
    sess = ws.create_session()
    sess.close(keep_session_for_resume=False)
    assert (data_dir / "config.json").is_file()
    # Registry writes are strictly no-op in dev/env/portable mode.
    assert write_registry_storage_prefs(data_dir=str(data_dir)) is False

    # Remove portable folder (portable uninstall)
    shutil.rmtree(portable_dir)
    assert not portable_dir.exists()
    assert not data_dir.exists()

    # %LOCALAPPDATA%\StridIt must not have been created
    if not local_app_existed_before:
        assert not local_app.exists()

    # No HKCU\Software\StridIt registry key created by this test
    if not reg_existed_before:
        assert not _reg_key_exists()


def test_installed_mode_unwritable_datadir_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Installed DataDir pointing to an unwritable folder falls back to default user storage."""
    from stridit.core import paths

    bad_dir = tmp_path / "unwritable_data"
    bad_dir.mkdir()
    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(
        paths,
        "_is_dir_writable",
        lambda p: Path(p).resolve() != bad_dir.resolve(),
    )
    prefs = paths.resolve_storage_preferences(
        registry_reader=lambda _subkey: {"DataDir": str(bad_dir)},
    )
    assert prefs.tier == "installed"
    assert prefs.data_dir != bad_dir.resolve()


def test_win32_job_object_lifecycle() -> None:
    """_Win32JobObject creates, terminates, and closes cleanly on Windows."""
    import subprocess

    from stridit.core.supervisor import _Win32JobObject

    job = _Win32JobObject()
    if os.name == "nt":
        assert job.active
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            assert job.assign(proc)
            job.terminate(1)
            rc = proc.wait(timeout=5.0)
            assert rc != 0
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2.0)
            job.close()
            assert not job.active
    else:
        job.close()
