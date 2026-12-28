"""Application configuration defaults, validation, and persistence (M0-02, docs/04 §7).

Satisfies FR-S01, FR-M02, FR-Y01, NFR-M1, NFR-M2, NFR-D3, D-05, D-08, D-11.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from stridit.core.atomic import atomic_write_json
from stridit.core.paths import get_config_path, get_default_export_dir, get_models_dir

VALID_QUALITY_DEFAULTS = frozenset({"final", "draft"})
VALID_MATTING_ENGINES = frozenset({"matanyone_e"})
VALID_MATTE_PRESETS = frozenset(
    {
        "prores422hq_gray",
        "png_sequence",
        "png16_sequence",
        "exr_sequence",
        "exr_rgba_sequence",
        "prores4444_alpha",
        "ffv1_gray",
        "x264_preview",
    }
)

# Settings that require an application restart to take full effect.
RESTART_REQUIRED_KEYS = frozenset(
    {
        "log_max_mb",
        "log_files",
        "vram_cap_gb",
        "ram_budget_gb",
    }
)


class ConfigValidationError(ValueError):
    """Raised when configuration values fail schema or range validation."""


@dataclass(frozen=True)
class AppConfig:
    """Validated application configuration matching docs/04 §7."""

    keep_session_for_resume: bool = False
    quality_default: str = "final"
    matte_preset_default: str = "prores422hq_gray"
    matting_engine: str = "matanyone_e"
    matting_budget_mp: float = 0.42
    refine_edges: bool = False
    vram_cap_gb: float = 3.2
    ram_budget_gb: float = 10.0
    proxy_max_h: int = 720
    log_max_mb: int = 5
    log_files: int = 3
    models_dir: str | None = None
    default_export_dir: str | None = None
    first_run_completed: bool = False
    autosave_interval_s: int = 60
    audio_volume: float = 1.0
    audio_muted: bool = False
    recent_files: tuple[str, ...] = ()
    workspace_splitter_sizes: tuple[int, ...] = ()
    clip_meta_collapsed: bool | None = None

    def resolved_models_dir(self) -> Path:
        """Return the resolved models directory path (always ``<data_root>\\models``)."""
        return get_models_dir()

    def resolved_default_export_dir(self) -> Path:
        """Return the resolved default export directory path."""
        return get_default_export_dir(self.default_export_dir)


_DEFAULT_CONFIG = AppConfig()
_KNOWN_KEYS: frozenset[str] = frozenset(f.name for f in fields(AppConfig))
_CONFIG_CACHE_LOCK = threading.Lock()
_CONFIG_CACHE: dict[str, tuple[int, int, AppConfig]] = {}


def _config_to_dict(config: AppConfig) -> dict[str, Any]:
    return {
        "keep_session_for_resume": config.keep_session_for_resume,
        "quality_default": config.quality_default,
        "matte_preset_default": config.matte_preset_default,
        "matting_engine": config.matting_engine,
        "matting_budget_mp": config.matting_budget_mp,
        "refine_edges": config.refine_edges,
        "vram_cap_gb": config.vram_cap_gb,
        "ram_budget_gb": config.ram_budget_gb,
        "proxy_max_h": config.proxy_max_h,
        "log_max_mb": config.log_max_mb,
        "log_files": config.log_files,
        "models_dir": config.models_dir,
        "default_export_dir": config.default_export_dir,
        "first_run_completed": config.first_run_completed,
        "autosave_interval_s": config.autosave_interval_s,
        "audio_volume": config.audio_volume,
        "audio_muted": config.audio_muted,
        "recent_files": list(config.recent_files),
        "workspace_splitter_sizes": list(config.workspace_splitter_sizes),
        "clip_meta_collapsed": config.clip_meta_collapsed,
    }


def _require_bool(raw: dict[str, Any], key: str, default: bool) -> bool:
    val = raw.get(key, default)
    if not isinstance(val, bool):
        raise ConfigValidationError(f"{key} must be a boolean, got {type(val).__name__}")
    return val


def _require_int(
    raw: dict[str, Any],
    key: str,
    default: int,
    *,
    min_val: int,
    max_val: int,
) -> int:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigValidationError(f"{key} must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ConfigValidationError(f"{key} must be between {min_val} and {max_val}, got {val}")
    return val


def _require_float(
    raw: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float,
    max_val: float,
) -> float:
    val = raw.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigValidationError(f"{key} must be a number, got {type(val).__name__}")
    fval = float(val)
    if fval < min_val or fval > max_val:
        raise ConfigValidationError(f"{key} must be between {min_val} and {max_val}, got {fval}")
    return fval


def validate_config_dict(raw: dict[str, Any]) -> AppConfig:
    """Validate a raw dictionary into an ``AppConfig`` instance."""
    if not isinstance(raw, dict):
        raise ConfigValidationError("Config root must be a JSON object")

    defaults = _DEFAULT_CONFIG
    unknown = sorted(set(raw.keys()) - _KNOWN_KEYS)
    if unknown:
        raise ConfigValidationError(f"Unknown config key(s): {', '.join(unknown)}")

    quality_default = raw.get("quality_default", defaults.quality_default)
    if not isinstance(quality_default, str) or quality_default not in VALID_QUALITY_DEFAULTS:
        raise ConfigValidationError(
            f"quality_default must be one of {sorted(VALID_QUALITY_DEFAULTS)}, "
            f"got {quality_default!r}"
        )

    matte_preset = raw.get("matte_preset_default", defaults.matte_preset_default)
    if not isinstance(matte_preset, str) or matte_preset not in VALID_MATTE_PRESETS:
        raise ConfigValidationError(
            f"matte_preset_default must be one of {sorted(VALID_MATTE_PRESETS)}, "
            f"got {matte_preset!r}"
        )

    matting_engine = raw.get("matting_engine", defaults.matting_engine)
    if not isinstance(matting_engine, str):
        raise ConfigValidationError(f"matting_engine must be a string, got {matting_engine!r}")
    # Gracefully migrate legacy config.json files that saved "matanyone2"
    if matting_engine == "matanyone2":
        matting_engine = "matanyone_e"
    if matting_engine not in VALID_MATTING_ENGINES:
        raise ConfigValidationError(
            f"matting_engine must be one of {sorted(VALID_MATTING_ENGINES)}, got {matting_engine!r}"
        )

    models_dir = raw.get("models_dir", defaults.models_dir)
    if models_dir is not None and (not isinstance(models_dir, str) or not models_dir.strip()):
        raise ConfigValidationError("models_dir must be a non-empty path string or null")

    default_export_dir = raw.get("default_export_dir", defaults.default_export_dir)
    if default_export_dir is not None and (
        not isinstance(default_export_dir, str) or not default_export_dir.strip()
    ):
        raise ConfigValidationError("default_export_dir must be a non-empty path string or null")

    raw_recent = raw.get("recent_files", defaults.recent_files)
    if isinstance(raw_recent, (list, tuple)) and all(isinstance(x, str) for x in raw_recent):
        recent_files = tuple(x for x in raw_recent if x.strip())[:8]
    else:
        raise ConfigValidationError("recent_files must be a list of path strings")

    raw_sizes = raw.get("workspace_splitter_sizes", defaults.workspace_splitter_sizes)
    if isinstance(raw_sizes, (list, tuple)) and all(
        isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in raw_sizes
    ):
        workspace_splitter_sizes = tuple(raw_sizes)
    else:
        raise ConfigValidationError("workspace_splitter_sizes must be a list of non-negative ints")

    clip_meta_collapsed = raw.get("clip_meta_collapsed", defaults.clip_meta_collapsed)
    if clip_meta_collapsed is not None and not isinstance(clip_meta_collapsed, bool):
        raise ConfigValidationError("clip_meta_collapsed must be a boolean or null")

    return AppConfig(
        keep_session_for_resume=_require_bool(
            raw, "keep_session_for_resume", defaults.keep_session_for_resume
        ),
        quality_default=quality_default,
        matte_preset_default=matte_preset,
        matting_engine=matting_engine,
        matting_budget_mp=_require_float(
            raw, "matting_budget_mp", defaults.matting_budget_mp, min_val=0.1, max_val=2.1
        ),
        refine_edges=_require_bool(raw, "refine_edges", defaults.refine_edges),
        vram_cap_gb=_require_float(
            raw, "vram_cap_gb", defaults.vram_cap_gb, min_val=1.0, max_val=24.0
        ),
        ram_budget_gb=_require_float(
            raw, "ram_budget_gb", defaults.ram_budget_gb, min_val=2.0, max_val=128.0
        ),
        proxy_max_h=_require_int(
            raw, "proxy_max_h", defaults.proxy_max_h, min_val=360, max_val=2160
        ),
        log_max_mb=_require_int(raw, "log_max_mb", defaults.log_max_mb, min_val=1, max_val=50),
        log_files=_require_int(raw, "log_files", defaults.log_files, min_val=1, max_val=10),
        models_dir=models_dir,
        default_export_dir=default_export_dir,
        first_run_completed=_require_bool(raw, "first_run_completed", defaults.first_run_completed),
        autosave_interval_s=_require_int(
            raw, "autosave_interval_s", defaults.autosave_interval_s, min_val=10, max_val=600
        ),
        audio_volume=_require_float(
            raw, "audio_volume", defaults.audio_volume, min_val=0.0, max_val=1.0
        ),
        audio_muted=_require_bool(raw, "audio_muted", defaults.audio_muted),
        recent_files=recent_files,
        workspace_splitter_sizes=workspace_splitter_sizes,
        clip_meta_collapsed=clip_meta_collapsed,
    )


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate ``config.json``; return defaults if the file does not exist."""
    cfg_path = path if path is not None else get_config_path()
    cache_key = str(cfg_path.resolve())
    try:
        st = cfg_path.stat()
    except OSError:
        with _CONFIG_CACHE_LOCK:
            _CONFIG_CACHE.pop(cache_key, None)
        return _DEFAULT_CONFIG
    with _CONFIG_CACHE_LOCK:
        cached = _CONFIG_CACHE.get(cache_key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Invalid JSON in {cfg_path.name}: {exc.msg}") from exc
    if not isinstance(raw, dict):
        raise ConfigValidationError(f"Config file {cfg_path.name} must contain a JSON object")
    cfg = validate_config_dict(raw)
    with _CONFIG_CACHE_LOCK:
        _CONFIG_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, cfg)
    return cfg


def save_config(config: AppConfig, path: Path | None = None) -> Path:
    """Persist ``config`` atomically to ``config.json``."""
    cfg_path = path if path is not None else get_config_path()
    payload = _config_to_dict(config)
    atomic_write_json(cfg_path, payload)
    cache_key = str(cfg_path.resolve())
    try:
        st = cfg_path.stat()
    except OSError:
        with _CONFIG_CACHE_LOCK:
            _CONFIG_CACHE.pop(cache_key, None)
    else:
        with _CONFIG_CACHE_LOCK:
            _CONFIG_CACHE[cache_key] = (st.st_mtime_ns, st.st_size, config)
    return cfg_path
