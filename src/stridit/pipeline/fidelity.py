"""Reusable export fidelity verifier (M2-04, NFR-F1, T-F01, T-F02, T-F08, T-F09)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from stridit.core.errors import BadInputError
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, run_tool, tail_stderr
from stridit.pipeline.presets import select_export_frame_rate
from stridit.pipeline.sourceinfo import SourceInfo


@dataclass(frozen=True)
class FidelityTuple:
    """Core fidelity properties compared against source/expected values."""

    frame_count: int
    display_w: int
    display_h: int
    fps_num: int
    fps_den: int
    duration_s: float
    timecode: str | None = None
    pix_fmt: str | None = None


@dataclass(frozen=True)
class FidelityReport:
    """Result of ``verify_fidelity`` with explicit mismatch descriptions."""

    passed: bool
    mismatches: tuple[str, ...]
    expected: FidelityTuple
    actual: FidelityTuple


def _parse_rational(raw: Any) -> tuple[int, int]:
    if isinstance(raw, str) and raw.strip() and raw.strip() not in {"0/0", "N/A"}:
        try:
            frac = Fraction(raw.strip())
            if frac > 0:
                return frac.numerator, frac.denominator
        except (ValueError, ZeroDivisionError):
            pass
    return 0, 1


def _probe_single_file(path: Path) -> FidelityTuple:
    if not path.is_file():
        raise BadInputError(f"Export output file does not exist: '{path}'")

    def _run_ffprobe(extra_args: list[str]) -> dict[str, Any]:
        res = run_tool(
            "ffprobe",
            [
                "-v",
                "error",
                "-select_streams",
                "v:0",
                *extra_args,
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                "-i",
                ffmpeg_path_arg(path),
            ],
            timeout_s=60.0,
        )
        if res.returncode != 0:
            raise BadInputError(
                f"ffprobe failed on '{path.name}': {tail_stderr(res.stderr, max_lines=5)}"
            )
        parsed: dict[str, Any] = json.loads(res.stdout.decode("utf-8"))
        return parsed

    data = _run_ffprobe([])
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    if not streams:
        raise BadInputError(f"No video stream in '{path.name}'")
    st = streams[0]

    raw_count = st.get("nb_frames") or 0
    try:
        frame_count = int(raw_count)
    except (TypeError, ValueError):
        frame_count = 0
    if frame_count <= 0:
        pkt_data = _run_ffprobe(["-count_packets"])
        pkt_streams = pkt_data.get("streams") or []
        if pkt_streams:
            st = pkt_streams[0]
            fmt = pkt_data.get("format") or fmt
            try:
                frame_count = int(st.get("nb_read_packets") or st.get("nb_frames") or 0)
            except (TypeError, ValueError):
                frame_count = 0
    if frame_count <= 0:
        full_data = _run_ffprobe(["-count_frames"])
        full_streams = full_data.get("streams") or []
        if full_streams:
            st = full_streams[0]
            fmt = full_data.get("format") or fmt
            try:
                frame_count = int(st.get("nb_read_frames") or st.get("nb_frames") or 0)
            except (TypeError, ValueError):
                frame_count = 0

    coded_w = int(st.get("width") or 0)
    coded_h = int(st.get("height") or 0)
    rot = 0
    for item in st.get("side_data_list") or []:
        if isinstance(item, dict) and "rotation" in item:
            rot = int(round(float(item["rotation"])))
            break
    if abs(rot) % 180 == 90:
        disp_w, disp_h = coded_h, coded_w
    else:
        disp_w, disp_h = coded_w, coded_h

    fps_num, fps_den = _parse_rational(st.get("r_frame_rate"))

    dur = 0.0
    for raw_dur in (st.get("duration"), fmt.get("duration")):
        if raw_dur is not None:
            try:
                dur = float(raw_dur)
                if dur > 0:
                    break
            except (TypeError, ValueError):
                pass
    if dur <= 0.0 and frame_count > 0 and fps_num > 0:
        dur = frame_count / (fps_num / fps_den)

    tc: str | None = None
    for tag_holder in (st.get("tags"), fmt.get("tags")):
        if isinstance(tag_holder, dict) and isinstance(tag_holder.get("timecode"), str):
            tc = tag_holder["timecode"].strip() or None
            if tc:
                break

    pix_fmt = str(st.get("pix_fmt")) if st.get("pix_fmt") else None
    return FidelityTuple(
        frame_count=frame_count,
        display_w=disp_w,
        display_h=disp_h,
        fps_num=fps_num,
        fps_den=fps_den,
        duration_s=dur,
        timecode=tc,
        pix_fmt=pix_fmt,
    )


def _probe_png_sequence(
    folder: Path, *, expected_fps: tuple[int, int] | None = None
) -> FidelityTuple:
    if not folder.is_dir():
        raise BadInputError(f"PNG sequence folder does not exist: '{folder}'")
    # PNG sequences keep the original discovery path; EXR sequences (float
    # gray/RGBA) fall back to *.exr discovery with identical probe semantics.
    files = sorted(folder.glob("*.png")) or sorted(folder.glob("*.exr"))
    if not files:
        raise BadInputError(f"PNG sequence folder is empty: '{folder}'")
    first = _probe_single_file(files[0])
    fps_num, fps_den = expected_fps if expected_fps is not None else (24, 1)
    dur = len(files) / (fps_num / fps_den) if fps_num > 0 else 0.0
    return FidelityTuple(
        frame_count=len(files),
        display_w=first.display_w,
        display_h=first.display_h,
        fps_num=fps_num,
        fps_den=fps_den,
        duration_s=dur,
        timecode=None,
        pix_fmt=first.pix_fmt,
    )


def probe_export_fidelity(
    output_path: Path,
    *,
    is_sequence: bool = False,
    expected_fps: tuple[int, int] | None = None,
) -> FidelityTuple:
    """Probe an exported file or PNG sequence folder into a ``FidelityTuple``."""
    if is_sequence:
        return _probe_png_sequence(output_path, expected_fps=expected_fps)
    return _probe_single_file(output_path)


def verify_fidelity(
    source_info: SourceInfo | dict[str, Any],
    output_path: Path,
    *,
    expected_frame_count: int | None = None,
    is_sequence: bool = False,
    check_timecode: bool = False,
) -> FidelityReport:
    """Verify exported output matches source fidelity tuple (NFR-F1, M2-04)."""
    if isinstance(source_info, SourceInfo):
        src_frames = source_info.frame_count
        src_w = source_info.display_w
        src_h = source_info.display_h
        src_tc = source_info.timecode
    else:
        src_frames = int(source_info["frame_count"])
        src_w = int(source_info["display_w"])
        src_h = int(source_info["display_h"])
        src_tc = source_info.get("timecode")

    exp_frames = expected_frame_count if expected_frame_count is not None else src_frames
    exp_num, exp_den = select_export_frame_rate(source_info)
    exp_fps = exp_num / exp_den
    exp_dur = exp_frames / exp_fps if exp_fps > 0 else 0.0

    expected = FidelityTuple(
        frame_count=exp_frames,
        display_w=src_w,
        display_h=src_h,
        fps_num=exp_num,
        fps_den=exp_den,
        duration_s=exp_dur,
        timecode=src_tc,
    )
    actual = probe_export_fidelity(
        output_path, is_sequence=is_sequence, expected_fps=(exp_num, exp_den)
    )

    mismatches: list[str] = []
    if actual.frame_count != expected.frame_count:
        mismatches.append(
            f"frame_count mismatch: expected {expected.frame_count}, got {actual.frame_count}"
        )
    if (actual.display_w, actual.display_h) != (expected.display_w, expected.display_h):
        mismatches.append(
            f"size mismatch: expected {expected.display_w}x{expected.display_h}, "
            f"got {actual.display_w}x{actual.display_h}"
        )
    if Fraction(actual.fps_num, max(1, actual.fps_den)) != Fraction(exp_num, exp_den):
        mismatches.append(
            f"fps mismatch: expected {exp_num}/{exp_den}, got {actual.fps_num}/{actual.fps_den}"
        )
    one_frame_s = (1.0 / exp_fps) + 1e-3 if exp_fps > 0 else 0.1
    if abs(actual.duration_s - expected.duration_s) > one_frame_s:
        mismatches.append(
            f"duration mismatch: expected {expected.duration_s:.4f}s ± {one_frame_s:.4f}s, "
            f"got {actual.duration_s:.4f}s"
        )
    if check_timecode and expected.timecode and actual.timecode != expected.timecode:
        mismatches.append(
            f"timecode mismatch: expected {expected.timecode!r}, got {actual.timecode!r}"
        )

    return FidelityReport(
        passed=not mismatches,
        mismatches=tuple(mismatches),
        expected=expected,
        actual=actual,
    )
