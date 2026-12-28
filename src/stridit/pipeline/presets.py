"""Export preset catalogue, size/time estimator, preflight checks, and VFR rate rule.

Satisfies M2-01, M2-06, M2-07, M2-09, M2-10, FR-E01, FR-E04, FR-E07, P-03, P-04, CR-04.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import shutil
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from stridit.core.errors import BadInputError, DiskFullError, MessageKey, format_user_message
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, run_tool
from stridit.pipeline.sourceinfo import SourceInfo

logger = logging.getLogger(__name__)

DEFAULT_RESERVE_BYTES = 1024**3  # 1 GB (FR-E04)


@dataclass(frozen=True)
class PresetSpec:
    """Definition and 4K E-M05/E-M21 calibration baseline for a matte export preset."""

    preset_id: str
    label: str
    extension: str
    is_sequence: bool
    supports_timecode: bool
    description: str
    mb_per_min_4k: float
    ms_per_frame_4k: float


MATTE_PRESETS: dict[str, PresetSpec] = {
    "prores422hq_gray": PresetSpec(
        preset_id="prores422hq_gray",
        label="ProRes 422 HQ (Grayscale)",
        extension=".mov",
        is_sequence=False,
        supports_timecode=True,
        description=(
            "Best for DaVinci Resolve external matte (10-bit 4:2:2 ProRes, full-range grayscale)."
        ),
        mb_per_min_4k=650.0,
        ms_per_frame_4k=212.7,
    ),
    "png_sequence": PresetSpec(
        preset_id="png_sequence",
        label="PNG Sequence (8-bit Gray)",
        extension="",
        is_sequence=True,
        supports_timecode=False,
        description="Lightweight numbered 8-bit grayscale PNG frames (%05d.png).",
        mb_per_min_4k=55.0,
        ms_per_frame_4k=54.9,
    ),
    "png16_sequence": PresetSpec(
        preset_id="png16_sequence",
        label="PNG Sequence (16-bit Gray)",
        extension="",
        is_sequence=True,
        supports_timecode=False,
        description=(
            "High-precision 16-bit grayscale PNG frames (%05d.png) with smooth edge gradients."
        ),
        mb_per_min_4k=110.0,
        ms_per_frame_4k=85.0,
    ),
    "exr_sequence": PresetSpec(
        preset_id="exr_sequence",
        label="OpenEXR Sequence (32-bit Float Gray)",
        extension="",
        is_sequence=True,
        supports_timecode=False,
        description=(
            "VFX-grade 32-bit float grayscale OpenEXR frames (frame_%06d.exr, ZIP16 compression)."
        ),
        # Grounded in 1080p ZIP16 matte probe scaled to 4K (varies with edge complexity).
        mb_per_min_4k=350.0,
        ms_per_frame_4k=180.0,
    ),
    "exr_rgba_sequence": PresetSpec(
        preset_id="exr_rgba_sequence",
        label="OpenEXR Sequence (32-bit Float Linear RGBA)",
        extension="",
        is_sequence=True,
        supports_timecode=False,
        description=(
            "VFX-grade 32-bit float linear-light RGBA OpenEXR frames "
            "(frame_%06d.exr, ZIP16, premultiplied alpha for Nuke/Fusion)."
        ),
        # Grounded in 1080p ZIP16 float32 RGBA probe scaled to 4K for photographic footage.
        mb_per_min_4k=18000.0,
        ms_per_frame_4k=420.0,
    ),
    "prores4444_alpha": PresetSpec(
        preset_id="prores4444_alpha",
        label="ProRes 4444 (RGBA Alpha)",
        extension=".mov",
        is_sequence=False,
        supports_timecode=True,
        description="10-bit ProRes 4444 with embedded Straight alpha over white.",
        mb_per_min_4k=2070.0,
        ms_per_frame_4k=318.6,
    ),
    "ffv1_gray": PresetSpec(
        preset_id="ffv1_gray",
        label="FFV1 Lossless (Grayscale MKV)",
        extension=".mkv",
        is_sequence=False,
        supports_timecode=False,
        description="Mathematically lossless 8-bit grayscale archival matte.",
        mb_per_min_4k=35.5,
        ms_per_frame_4k=35.5,
    ),
    "x264_preview": PresetSpec(
        preset_id="x264_preview",
        label="H.264 Preview (MP4)",
        extension=".mp4",
        is_sequence=False,
        supports_timecode=False,
        description="Compact 8-bit H.264 CRF 12 matte for fast review.",
        mb_per_min_4k=63.0,
        ms_per_frame_4k=178.4,
    ),
}


@dataclass(frozen=True)
class ExportEstimate:
    """Estimated output size and encode duration."""

    bytes_est: int
    seconds_est: float


@dataclass(frozen=True)
class SpaceCheckResult:
    """Outcome of FR-E04 free-space preflight check."""

    ok: bool
    free_bytes: int
    estimated_bytes: int
    warning: str | None = None


def get_preset_spec(preset_id: str) -> PresetSpec:
    spec = MATTE_PRESETS.get(preset_id)
    if spec is None:
        raise BadInputError(
            f"Unsupported matte preset {preset_id!r}; expected one of {sorted(MATTE_PRESETS)}"
        )
    return spec


def estimate_export(
    preset_id: str,
    w: int,
    h: int,
    frame_count: int,
    *,
    fps: float = 24.0,
    mode: str = "matte",
) -> ExportEstimate:
    """Estimate output bytes and encode seconds from E-M05/E-M21 4K baselines (M2-01)."""
    if w <= 0 or h <= 0 or frame_count <= 0:
        raise BadInputError(f"Invalid export dimensions/count: {w}x{h}, frames={frame_count}")
    safe_fps = fps if fps > 0.0 else 24.0
    area_scale = max(0.02, (w * h) / float(3840 * 2160))
    duration_min = (frame_count / safe_fps) / 60.0

    if mode == "composite":
        mb_per_min_4k = 100.0
        ms_per_frame_4k = 20.0
    elif mode == "alpha_video":
        mb_per_min_4k = 2070.0
        ms_per_frame_4k = 318.6
    else:
        spec = get_preset_spec(preset_id)
        mb_per_min_4k = spec.mb_per_min_4k
        ms_per_frame_4k = spec.ms_per_frame_4k

    bytes_est = max(1024, int(mb_per_min_4k * area_scale * duration_min * 1024 * 1024))
    seconds_est = max(0.1, (ms_per_frame_4k * area_scale * frame_count) / 1000.0)
    return ExportEstimate(bytes_est=bytes_est, seconds_est=seconds_est)


def _parse_rational_tuple(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, str) or not raw.strip() or raw.strip() in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(raw.strip())
    except (ValueError, ZeroDivisionError):
        return None
    if frac <= 0:
        return None
    return frac.numerator, frac.denominator


def select_export_frame_rate(source_info: SourceInfo | dict[str, Any]) -> tuple[int, int]:
    """Return exact rational ``(fps_num, fps_den)`` per CR-04 / P-03.

    CFR (``vfr=False``) uses ``r_frame_rate``; VFR (``vfr=True``) uses
    ``avg_frame_rate`` so exported duration matches DaVinci Resolve's VFR conform.
    """
    r_rate: Any
    avg_rate: Any
    if isinstance(source_info, SourceInfo):
        vfr = source_info.vfr
        r_rate = source_info.r_frame_rate
        avg_rate = source_info.avg_frame_rate
    else:
        vfr = bool(source_info.get("vfr", False))
        r_rate = source_info.get("r_frame_rate")
        avg_rate = source_info.get("avg_frame_rate")

    primary, fallback = (avg_rate, r_rate) if vfr else (r_rate, avg_rate)
    parsed = _parse_rational_tuple(primary) or _parse_rational_tuple(fallback)
    return parsed if parsed is not None else (24, 1)


def default_output_name(source_path: str | Path, preset_id: str, *, mode: str = "matte") -> str:
    """Return default export filename ``<source>_matte_<preset><ext>`` (FR-E07)."""
    stem = Path(source_path).stem
    if mode == "composite":
        return f"{stem}_composite.mp4"
    if mode == "alpha_video":
        return f"{stem}_alpha.mov"
    spec = get_preset_spec(preset_id)
    return f"{stem}_matte_{spec.preset_id}{spec.extension}"


def _probe_writable_dir(directory: Path) -> None:
    probe = directory / f".vmt_write_probe_{uuid.uuid4().hex[:8]}.tmp"
    try:
        with probe.open("wb") as fh:
            fh.write(b"0")
    except OSError as exc:
        raise BadInputError(f"Destination folder is not writable ({directory}): {exc}") from exc
    finally:
        if probe.exists():
            with contextlib.suppress(OSError):
                probe.unlink()


def validate_destination(
    dest: Path,
    *,
    source_path: Path | None = None,
    overwrite: bool = False,
) -> None:
    """Validate destination path against source-untouched, overwrite, and writability rules."""
    if source_path is not None:
        try:
            if dest.resolve() == source_path.resolve():
                raise BadInputError(
                    "Export destination cannot be the same as the source video (FR-M04)."
                )
        except OSError:
            pass

    if dest.exists() and not overwrite:
        raise BadInputError(format_user_message(MessageKey.OUTPUT_EXISTS, name=dest.name))

    parent = dest.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise BadInputError(f"Cannot create destination folder '{parent}': {exc}") from exc

    _probe_writable_dir(parent)


def _format_bytes(nbytes: int) -> str:
    gb = nbytes / float(1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = nbytes / float(1024**2)
    return f"{mb:.1f} MB"


def check_free_space(
    dest_dir: Path,
    estimated_bytes: int,
    *,
    reserve_bytes: int = DEFAULT_RESERVE_BYTES,
) -> SpaceCheckResult:
    """Enforce FR-E04 free-space preflight (refuse > free - 1 GB; warn > 80%)."""
    probe_dir = dest_dir
    while not probe_dir.exists() and probe_dir.parent != probe_dir:
        probe_dir = probe_dir.parent

    try:
        usage = shutil.disk_usage(probe_dir)
    except OSError as exc:
        raise BadInputError(f"Cannot query free disk space for '{dest_dir}': {exc}") from exc

    free_bytes = int(usage.free)
    usable_bytes = max(0, free_bytes - reserve_bytes)
    if estimated_bytes > usable_bytes:
        raise DiskFullError(
            format_user_message(
                MessageKey.DISK_WOULD_FILL,
                size=_format_bytes(estimated_bytes),
                free=_format_bytes(free_bytes),
            )
        )

    warning: str | None = None
    if free_bytes > 0 and estimated_bytes > int(0.8 * free_bytes):
        warning = (
            f"Export estimate ({_format_bytes(estimated_bytes)}) exceeds 80% of "
            f"free space ({_format_bytes(free_bytes)})."
        )
    return SpaceCheckResult(
        ok=True,
        free_bytes=free_bytes,
        estimated_bytes=estimated_bytes,
        warning=warning,
    )


@functools.lru_cache(maxsize=1)
def detect_nvenc_available() -> bool:
    """Return True if ``h264_nvenc`` is usable on this GPU/FFmpeg build (M2-10, R-16)."""
    try:
        res = run_tool(
            "ffmpeg",
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.1",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            timeout_s=10.0,
        )
        ok = res.returncode == 0
    except Exception:
        ok = False
    logger.info("NVENC availability probe: %s", ok)
    return ok


def ffmpeg_safe_path(path: Path) -> str:
    """Convenience re-export for destination paths."""
    return ffmpeg_path_arg(path)
