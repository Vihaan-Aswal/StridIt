"""Unit test for T-I01 portable onedir clean-removal verification (P-11, NFR-I1)."""

from __future__ import annotations

import json
import os
import shutil
import winreg
from pathlib import Path

from stridit.core.config import AppConfig, save_config
from stridit.core.identity import APP_NAME
from stridit.core.workspace import WorkspaceManager


def test_ti01_portable_clean_removal_leaves_zero_artifacts(tmp_path: Path) -> None:
    """T-I01 (P-11): Removing portable folder + data leaves 0 files, 0 LOCALAPPDATA, 0 reg keys."""
    local_app = Path(os.environ.get("LOCALAPPDATA", "")) / APP_NAME
    local_app_existed_before = local_app.exists()

    portable_dir = tmp_path / "VMT_portable_test"
    data_dir = portable_dir / "data"
    portable_dir.mkdir(parents=True, exist_ok=True)
    (portable_dir / "portable.json").write_text(json.dumps({"data_dir": "data"}), encoding="utf-8")

    # Simulate runtime config + session creation strictly inside portable data_dir
    save_config(AppConfig(), path=data_dir / "config.json")
    ws = WorkspaceManager(data_root=data_dir)
    sess = ws.create_session()
    sess.close(keep_session_for_resume=False)
    assert (data_dir / "config.json").is_file()

    # Remove portable folder (portable uninstall)
    shutil.rmtree(portable_dir)
    assert not portable_dir.exists()
    assert not data_dir.exists()

    # %LOCALAPPDATA%\VMT must not have been created
    if not local_app_existed_before:
        assert not local_app.exists()

    # No HKCU\Software\VMT registry key created
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, f"Software\\{APP_NAME}"):
            reg_exists = True
    except FileNotFoundError:
        reg_exists = False
    assert not reg_exists
