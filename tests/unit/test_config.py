"""Unit tests for M0-02 configuration, paths, and atomic writes."""

from __future__ import annotations

from pathlib import Path

import pytest

from stridit.core.atomic import atomic_write_bytes, atomic_write_json
from stridit.core.config import (
    AppConfig,
    ConfigValidationError,
    load_config,
    save_config,
    validate_config_dict,
)
from stridit.core.paths import get_config_path, get_data_root, get_models_dir


def test_paths_honor_stridit_data_dir(stridit_data_dir: Path) -> None:
    assert get_data_root() == stridit_data_dir.resolve()
    assert get_config_path().parent == stridit_data_dir.resolve()
    assert get_models_dir() == stridit_data_dir.resolve() / "models"


def test_load_config_returns_defaults_when_missing(stridit_data_dir: Path) -> None:
    cfg = load_config()
    assert cfg.keep_session_for_resume is False
    assert cfg.matte_preset_default == "prores422hq_gray"
    assert cfg.matting_budget_mp == pytest.approx(0.42)
    assert cfg.vram_cap_gb == pytest.approx(3.2)
    assert cfg.ram_budget_gb == pytest.approx(10.0)
    assert cfg.proxy_max_h == 720
    assert cfg.log_max_mb == 5
    assert cfg.log_files == 3
    assert cfg.resolved_models_dir() == stridit_data_dir.resolve() / "models"


def test_save_and_load_config_roundtrip(stridit_data_dir: Path) -> None:
    custom = AppConfig(
        keep_session_for_resume=True,
        quality_default="draft",
        matte_preset_default="png_sequence",
        refine_edges=True,
        proxy_max_h=540,
    )
    saved_path = save_config(custom)
    assert saved_path == get_config_path()
    assert not saved_path.with_name(f"{saved_path.name}.partial").exists()
    assert load_config() == custom


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"unknown_key": 1},
        {"quality_default": "ultra"},
        {"matte_preset_default": "avi_raw"},
        {"vram_cap_gb": 0.2},
        {"vram_cap_gb": "3.2"},
        {"keep_session_for_resume": "yes"},
        {"log_files": 0},
        {"proxy_max_h": True},
        {"models_dir": "   "},
    ],
)
def test_validate_config_rejects_bad_values(bad_payload: dict[str, object]) -> None:
    with pytest.raises(ConfigValidationError):
        validate_config_dict(bad_payload)


def test_load_config_rejects_corrupt_json(stridit_data_dir: Path) -> None:
    get_config_path().write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Invalid JSON"):
        load_config()


def test_atomic_write_retries_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "data.bin"
    attempts = {"count": 0}
    real_replace = __import__("os").replace

    def flaky_replace(src: Path, dst: Path) -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("Simulated AV lock")
        real_replace(src, dst)

    monkeypatch.setattr("stridit.core.atomic.os.replace", flaky_replace)
    monkeypatch.setattr("stridit.core.atomic.REPLACE_BACKOFF_SEC", 0.001)

    atomic_write_bytes(target, b"hello-vmt")
    assert attempts["count"] == 3
    assert target.read_bytes() == b"hello-vmt"
    assert not (tmp_path / "data.bin.partial").exists()


def test_atomic_write_cleans_up_partial_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "fail.json"

    def always_fail(src: Path, dst: Path) -> None:
        raise PermissionError("Locked")

    monkeypatch.setattr("stridit.core.atomic.os.replace", always_fail)
    monkeypatch.setattr("stridit.core.atomic.REPLACE_BACKOFF_SEC", 0.001)

    with pytest.raises(PermissionError):
        atomic_write_json(target, {"a": 1})

    assert not target.exists()
    assert not (tmp_path / "fail.json.partial").exists()
