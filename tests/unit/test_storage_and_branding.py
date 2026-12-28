"""StridIt 1.0.0 branding, 3-tier user storage, first-run, and CLI open tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from stridit.app.__main__ import parse_startup_open_path
from stridit.app.first_run_dialog import FirstRunDialog, should_show_first_run
from stridit.core.config import AppConfig, load_config, save_config, validate_config_dict
from stridit.core.identity import (
    APP_NAME,
    APP_USER_MODEL_ID,
    APP_VERSION,
    DATA_DIR_ENV_VAR,
    LEGACY_DATA_DIR_ENV_VAR,
    LEGACY_PROJECT_FILE_EXTENSION,
    PORTABLE_CONFIG_FILENAME,
    PROJECT_FILE_EXTENSION,
    REGISTRY_KEY_PATH,
    UI_EXECUTABLE_NAME,
)
from stridit.core.paths import (
    build_reveal_command,
    resolve_storage_preferences,
    write_registry_storage_prefs,
)
from stridit.pipeline.project import (
    ProjectMediaRef,
    VmtProject,
    find_autosave,
    is_project_file,
    load_project,
    save_project,
)


def _ensure_app() -> None:
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        QApplication([])


def test_stridit_identity_constants() -> None:
    assert APP_NAME == "StridIt"
    assert APP_VERSION == "1.2.0"
    assert UI_EXECUTABLE_NAME == "StridIt.exe"
    assert PROJECT_FILE_EXTENSION == ".stridit.json"
    assert LEGACY_PROJECT_FILE_EXTENSION == ".vmt.json"
    assert REGISTRY_KEY_PATH == r"Software\StridIt"
    assert APP_USER_MODEL_ID == "StridIt.Desktop.App"


def test_storage_three_tier_resolution_and_registry_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Tier 1: Env override (STRIDIT_DATA_DIR takes precedence over portable/registry)
    env_a = tmp_path / "env_a"
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(env_a))
    prefs_env = resolve_storage_preferences(registry_reader=lambda _k: {"DataDir": str(tmp_path)})
    assert prefs_env.tier == "env"
    assert prefs_env.data_dir == env_a.resolve()
    # Registry writes are strictly no-op when env override is active (no live HKCU mutation)
    assert write_registry_storage_prefs(data_dir=str(tmp_path)) is False

    # Tier 2: portable.json beside exe
    monkeypatch.delenv(DATA_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(LEGACY_DATA_DIR_ENV_VAR, raising=False)
    exe_dir = tmp_path / "portable_app"
    exe_dir.mkdir()
    (exe_dir / PORTABLE_CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "data_dir": "./data",
                "models_dir": "./models_custom",
                "default_export_dir": "./exports_custom",
            }
        ),
        encoding="utf-8",
    )
    prefs_port = resolve_storage_preferences(
        exe_dir=exe_dir, registry_reader=lambda _k: {"DataDir": str(tmp_path / "reg")}
    )
    assert prefs_port.tier == "portable"
    assert prefs_port.data_dir == (exe_dir / "data").resolve()
    # AI models always live inside <data_root>\models (legacy models_dir ignored)
    assert prefs_port.models_dir == (exe_dir / "data" / "models").resolve()
    assert prefs_port.default_export_dir == (exe_dir / "exports_custom").resolve()

    # Tier 3: Installed mode via mocked HKCU registry
    reg_data = tmp_path / "reg_data"
    reg_models = tmp_path / "reg_models"
    reg_exports = tmp_path / "reg_exports"
    prefs_inst = resolve_storage_preferences(
        exe_dir=tmp_path / "no_portable",
        registry_reader=lambda _k: {
            "DataDir": str(reg_data),
            "ModelsDir": str(reg_models),
            "DefaultExportDir": str(reg_exports),
        },
    )
    assert prefs_inst.tier == "installed"
    assert prefs_inst.data_dir == reg_data.resolve()
    assert prefs_inst.models_dir == (reg_data / "models").resolve()
    assert prefs_inst.default_export_dir == reg_exports.resolve()

    # Injectable registry writer test (never touches real HKCU)
    written: list[tuple[str, dict[str, str | None]]] = []

    def _fake_writer(subkey: str, vals: dict[str, str | None]) -> bool:
        written.append((subkey, vals))
        return True

    assert (
        write_registry_storage_prefs(
            data_dir=str(reg_data),
            default_export_dir=str(reg_exports),
            writer=_fake_writer,
        )
        is True
    )
    assert written[0][0] == REGISTRY_KEY_PATH
    assert written[0][1]["DataDir"] == str(reg_data)
    assert "ModelsDir" not in written[0][1]


def test_legacy_vmt_project_read_and_stridit_save(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"0" * 1024)
    legacy_path = tmp_path / f"old{LEGACY_PROJECT_FILE_EXTENSION}"
    new_path = tmp_path / f"new{PROJECT_FILE_EXTENSION}"
    assert is_project_file(legacy_path) is True
    assert is_project_file(new_path) is True
    assert is_project_file(clip) is False

    proj = VmtProject(version=2, media=ProjectMediaRef.from_file(clip))
    save_project(legacy_path, proj)
    loaded = load_project(legacy_path)
    assert loaded.media.path == str(clip.resolve())
    save_project(new_path, loaded)
    assert load_project(new_path).version == 2

    # Legacy autosave fallback
    autosave_dir = tmp_path / "autosave"
    autosave_dir.mkdir()
    legacy_auto = autosave_dir / f"latest{LEGACY_PROJECT_FILE_EXTENSION}"
    legacy_auto.write_text("{}", encoding="utf-8")
    assert find_autosave(tmp_path) == legacy_auto


def test_first_run_dialog_suppression_and_config_roundtrip(tmp_path: Path) -> None:
    _ensure_app()
    # Suppressed under offscreen / pytest
    assert should_show_first_run(AppConfig(first_run_completed=False)) is False
    assert should_show_first_run(AppConfig(first_run_completed=True)) is False

    cfg = validate_config_dict({"default_export_dir": str(tmp_path), "first_run_completed": True})
    assert cfg.default_export_dir == str(tmp_path)
    assert cfg.first_run_completed is True

    dlg = FirstRunDialog(config=AppConfig())
    try:
        dlg.export_dir_edit.setText(str(tmp_path / "exports"))
        res = dlg.result_config()
        assert res.first_run_completed is True
        assert res.default_export_dir == str(tmp_path / "exports")
    finally:
        dlg.close()

    cfg_file = tmp_path / "config.json"
    save_config(res, cfg_file)
    reloaded = load_config(cfg_file)
    assert reloaded.first_run_completed is True
    assert reloaded.default_export_dir == str(tmp_path / "exports")


def test_parse_startup_open_path(tmp_path: Path) -> None:
    clip = tmp_path / "demo.mp4"
    clip.write_bytes(b"123")
    assert parse_startup_open_path(["StridIt.exe", "--flag", str(clip)]) == clip.resolve()
    assert parse_startup_open_path(["StridIt.exe", "--smoke-launch"]) is None
    assert parse_startup_open_path(["StridIt.exe", str(tmp_path / "missing.mp4")]) is None


def test_build_reveal_command_handles_spaces_and_dirs(tmp_path: Path) -> None:
    import os

    folder = tmp_path / "my exports folder"
    folder.mkdir()
    video = folder / "shot 01 final.mp4"
    video.write_bytes(b"ok")

    # Regular file with spaces: "/select," MUST be a separate arg so only the path is quoted
    cmd_file = build_reveal_command(video)
    assert cmd_file == ["explorer.exe", "/select,", os.path.normpath(str(video.resolve()))]

    # Forward slashes are normalized to backslashes on Windows
    fwd = Path(str(video).replace("\\", "/"))
    assert build_reveal_command(fwd) == cmd_file

    # Existing sequence directory opens the folder directly
    assert build_reveal_command(folder) == [
        "explorer.exe",
        os.path.normpath(str(folder.resolve())),
    ]

    # Missing file falls back to its existing parent directory
    missing = folder / "deleted.mp4"
    assert build_reveal_command(missing) == [
        "explorer.exe",
        os.path.normpath(str(folder.resolve())),
    ]
