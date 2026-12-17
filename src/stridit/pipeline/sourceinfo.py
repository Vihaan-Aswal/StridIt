"""Source media probing and input compatibility policy (M1-01, FR-M01, FR-M03, FR-M05, P-13)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from stridit.core.errors import BadInputError
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, run_tool, tail_stderr

logger = logging.getLogger(__name__)

_HDR_TRANSFERS: frozenset[str] = frozenset({"smpte2084", "arib-std-b67"})
_BIT_DEPTH_RE = re.compile(r"p(10|12|14|16)(?:le|be)?$|^(?:rgb|bgr|gray|ya)(10|12|16)(?:le|be)?$")


@dataclass(frozen=True)
class ColorTags:
    """Source colour metadata preserved verbatim (docs/04 §2.5, docs/05 §1)."""

    range: str | None = None
    matrix: str | None = None
    transfer: str | None = None
    primaries: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "range": self.range,
            "matrix": self.matrix,
            "transfer": self.transfer,
            "primaries": self.primaries,
        }


@dataclass(frozen=True)
class AudioStreamInfo:
    """Audio stream summary (docs/04 §2.5)."""

    codec: str
    rate: int
    channels: int

    def to_dict(self) -> dict[str, Any]:
        return {"codec": self.codec, "rate": self.rate, "channels": self.channels}


@dataclass(frozen=True)
class SourceInfo:
    """Probed source metadata matching docs/04 §2.5 and docs/05 §1 & §9."""

    path: str
    container: str
    codec: str
    profile: str | None
    pix_fmt: str
    bit_depth: int
    coded_w: int
    coded_h: int
    rotation: int
    display_w: int
    display_h: int
    r_frame_rate: str
    avg_frame_rate: str
    vfr: bool
    frame_count: int
    duration_s: float
    color: ColorTags
    timecode: str | None
    audio: list[AudioStreamInfo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sample_aspect_ratio: str | None = None
    video_stream_count: int = 1
    start_time_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the canonical docs/04 §2.5 dictionary."""
        return {
            "path": self.path,
            "container": self.container,
            "codec": self.codec,
            "profile": self.profile,
            "pix_fmt": self.pix_fmt,
            "bit_depth": self.bit_depth,
            "coded_w": self.coded_w,
            "coded_h": self.coded_h,
            "rotation": self.rotation,
            "display_w": self.display_w,
            "display_h": self.display_h,
            "r_frame_rate": self.r_frame_rate,
            "avg_frame_rate": self.avg_frame_rate,
            "vfr": self.vfr,
            "frame_count": self.frame_count,
            "duration_s": self.duration_s,
            "color": self.color.to_dict(),
            "timecode": self.timecode,
            "audio": [a.to_dict() for a in self.audio],
            "warnings": list(self.warnings),
            "sample_aspect_ratio": self.sample_aspect_ratio,
            "video_stream_count": self.video_stream_count,
            "start_time_s": self.start_time_s,
        }


def _parse_fraction(value: str | None) -> Fraction | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        frac = Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None
    return frac if frac > 0 else None


def _is_vfr(r_rate: str, avg_rate: str) -> bool:
    rf = _parse_fraction(r_rate)
    af = _parse_fraction(avg_rate)
    if rf is None or af is None:
        return False
    diff = abs(float(rf) - float(af)) / max(float(rf), float(af))
    return diff > 0.01


def _extract_rotation(stream: dict[str, Any]) -> int:
    side_data = stream.get("side_data_list")
    if isinstance(side_data, list):
        for item in side_data:
            if isinstance(item, dict) and "rotation" in item:
                try:
                    return int(round(float(item["rotation"])))
                except (TypeError, ValueError):
                    pass
    tags = stream.get("tags")
    if isinstance(tags, dict) and "rotate" in tags:
        try:
            return int(round(float(tags["rotate"])))
        except (TypeError, ValueError):
            pass
    return 0


def _infer_bit_depth(stream: dict[str, Any], pix_fmt: str) -> int:
    raw = stream.get("bits_per_raw_sample")
    if raw is not None:
        try:
            val = int(raw)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    match = _BIT_DEPTH_RE.search(pix_fmt.lower())
    if match:
        group = match.group(1) or match.group(2)
        if group:
            return int(group)
    return 8


def _extract_timecode(
    streams: list[dict[str, Any]], fmt: dict[str, Any], v_stream: dict[str, Any]
) -> str | None:
    v_tags = v_stream.get("tags")
    if isinstance(v_tags, dict):
        tc = v_tags.get("timecode")
        if isinstance(tc, str) and tc.strip():
            return tc.strip()
    fmt_tags = fmt.get("tags")
    if isinstance(fmt_tags, dict):
        tc = fmt_tags.get("timecode")
        if isinstance(tc, str) and tc.strip():
            return tc.strip()
    for st in streams:
        if st.get("codec_tag_string") == "tmcd" or st.get("codec_type") == "data":
            tags = st.get("tags")
            if isinstance(tags, dict):
                tc = tags.get("timecode")
                if isinstance(tc, str) and tc.strip():
                    return tc.strip()
    return None


def _is_anamorphic_sar(sar: str | None) -> bool:
    if not sar or sar in {"1:1", "0:1", "N/A"}:
        return False
    parts = sar.split(":")
    if len(parts) != 2:
        return False
    try:
        num = int(parts[0])
        den = int(parts[1])
    except ValueError:
        return False
    return num > 0 and den > 0 and num != den


def _extract_color_tags(stream: dict[str, Any]) -> ColorTags:
    def _opt(key: str) -> str | None:
        val = stream.get(key)
        return str(val) if isinstance(val, str) and val.strip() else None

    return ColorTags(
        range=_opt("color_range"),
        matrix=_opt("color_space"),
        transfer=_opt("color_transfer"),
        primaries=_opt("color_primaries"),
    )


def _check_midstream_resolution_change(path_arg: str) -> None:
    """Refuse streams whose frame dimensions change mid-stream (docs/05 §9)."""
    res = run_tool(
        "ffprobe",
        [
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=width,height",
            "-of",
            "csv=p=0",
            "-i",
            path_arg,
        ],
        timeout_s=60.0,
    )
    if res.returncode != 0:
        return
    dims: set[str] = set()
    for line in res.stdout.decode("utf-8", errors="replace").splitlines():
        cleaned = line.strip()
        if cleaned:
            dims.add(cleaned)
            if len(dims) > 1:
                raise BadInputError(
                    "Resolution changes inside the video stream are not supported in v1."
                )


def probe_source(
    path: str | Path,
    *,
    check_resolution_change: bool = False,
) -> SourceInfo:
    """Probe a media file with ``ffprobe`` and enforce input compatibility policy.

    Args:
        path: Path to the source media file (read-only, never modified).
        check_resolution_change: If True, inspect frame dimensions to refuse
            mid-stream resolution changes (docs/05 §9).
    """
    p = Path(path)
    path_arg = ffmpeg_path_arg(p)

    try:
        stat = Path(path_arg).stat()
    except OSError as exc:
        raise BadInputError(f"Cannot access media file '{p}': {exc}") from exc

    if stat.st_size == 0:
        raise BadInputError(f"Media file is empty (0 bytes): '{p.name}'.")

    res = run_tool(
        "ffprobe",
        [
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            "-i",
            path_arg,
        ],
        timeout_s=30.0,
    )
    if res.returncode != 0:
        detail = tail_stderr(res.stderr, max_lines=5)
        raise BadInputError(
            f"Unreadable or corrupt media file '{p.name}': {detail or 'ffprobe failed'}"
        )

    try:
        data = json.loads(res.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadInputError(f"Invalid probe output for '{p.name}': {exc}") from exc

    streams = data.get("streams")
    fmt = data.get("format")
    if not isinstance(streams, list) or not isinstance(fmt, dict):
        raise BadInputError(f"Unreadable media container in '{p.name}'.")

    video_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"]
    if not video_streams:
        raise BadInputError(
            f"No video stream found in '{p.name}' (audio-only or unsupported file)."
        )

    v_stream = video_streams[0]
    coded_w = int(v_stream.get("width") or 0)
    coded_h = int(v_stream.get("height") or 0)
    if coded_w <= 0 or coded_h <= 0:
        raise BadInputError(f"Invalid video dimensions ({coded_w}x{coded_h}) in '{p.name}'.")

    if check_resolution_change:
        _check_midstream_resolution_change(path_arg)

    rotation = _extract_rotation(v_stream)
    if abs(rotation) % 180 == 90:
        display_w, display_h = coded_h, coded_w
    else:
        display_w, display_h = coded_w, coded_h

    r_frame_rate = str(v_stream.get("r_frame_rate") or "0/0")
    avg_frame_rate = str(v_stream.get("avg_frame_rate") or r_frame_rate)
    vfr = _is_vfr(r_frame_rate, avg_frame_rate)

    duration_s = 0.0
    for raw_dur in (v_stream.get("duration"), fmt.get("duration")):
        if raw_dur is not None:
            try:
                duration_s = float(raw_dur)
                if duration_s > 0:
                    break
            except (TypeError, ValueError):
                pass

    frame_count = 0
    raw_nb = v_stream.get("nb_frames")
    if raw_nb is not None:
        try:
            frame_count = int(raw_nb)
        except (TypeError, ValueError):
            frame_count = 0
    if frame_count <= 0 and duration_s > 0:
        af = _parse_fraction(avg_frame_rate) or _parse_fraction(r_frame_rate)
        if af is not None:
            frame_count = max(1, int(round(duration_s * float(af))))

    pix_fmt = str(v_stream.get("pix_fmt") or "unknown")
    bit_depth = _infer_bit_depth(v_stream, pix_fmt)
    color = _extract_color_tags(v_stream)
    timecode = _extract_timecode(streams, fmt, v_stream)
    sar = v_stream.get("sample_aspect_ratio")
    sar_str = str(sar) if isinstance(sar, str) and sar.strip() else None

    audio: list[AudioStreamInfo] = []
    for st in streams:
        if isinstance(st, dict) and st.get("codec_type") == "audio":
            audio.append(
                AudioStreamInfo(
                    codec=str(st.get("codec_name") or "unknown"),
                    rate=int(st.get("sample_rate") or 0),
                    channels=int(st.get("channels") or 0),
                )
            )

    start_time_s = 0.0
    for raw_st in (v_stream.get("start_time"), fmt.get("start_time")):
        if raw_st is not None:
            try:
                start_time_s = float(raw_st)
                break
            except (TypeError, ValueError):
                pass

    warnings: list[str] = []
    if vfr:
        warnings.append("vfr")
    if rotation % 360 != 0:
        warnings.append("rotation")
    if bit_depth > 8:
        warnings.append("high_bit_depth")
    transfer_low = (color.transfer or "").lower()
    if transfer_low in _HDR_TRANSFERS or "log" in transfer_low:
        warnings.append("hdr_or_log")
    if all(
        v is None or v.lower() == "unknown"
        for v in (color.range, color.matrix, color.transfer, color.primaries)
    ):
        warnings.append("no_color_tags")
    if len(video_streams) > 1:
        warnings.append("multiple_video_streams")
    if _is_anamorphic_sar(sar_str):
        warnings.append("anamorphic")
    if abs(start_time_s) > 1e-3:
        warnings.append("start_time_offset")

    logger.info(
        "Probed %s: %dx%d (display %dx%d, rot=%d), %s/%s, frames=%d, warnings=%s",
        p.name,
        coded_w,
        coded_h,
        display_w,
        display_h,
        rotation,
        r_frame_rate,
        avg_frame_rate,
        frame_count,
        warnings,
    )

    return SourceInfo(
        path=str(p),
        container=str(fmt.get("format_name") or "unknown"),
        codec=str(v_stream.get("codec_name") or "unknown"),
        profile=str(v_stream["profile"]) if v_stream.get("profile") is not None else None,
        pix_fmt=pix_fmt,
        bit_depth=bit_depth,
        coded_w=coded_w,
        coded_h=coded_h,
        rotation=rotation,
        display_w=display_w,
        display_h=display_h,
        r_frame_rate=r_frame_rate,
        avg_frame_rate=avg_frame_rate,
        vfr=vfr,
        frame_count=frame_count,
        duration_s=duration_s,
        color=color,
        timecode=timecode,
        audio=audio,
        warnings=warnings,
        sample_aspect_ratio=sar_str,
        video_stream_count=len(video_streams),
        start_time_s=start_time_s,
    )
