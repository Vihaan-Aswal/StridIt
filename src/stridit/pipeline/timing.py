"""0-based frame timing index from packet timestamps (M1-02, FR-M07, docs/05 §2 & §9)."""

from __future__ import annotations

import bisect
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av

from stridit.core.errors import BadInputError
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, run_tool, tail_stderr
from stridit.pipeline.sourceinfo import SourceInfo, probe_source

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FrameEntry:
    """Single indexed video frame in 0-based presentation order."""

    index: int
    pts: int | None
    pts_time: float
    dts_time: float | None
    duration_s: float | None
    is_keyframe: bool


@dataclass(frozen=True)
class FrameIndex:
    """0-based frame index, start offset, edit-list impact, and timecode (FR-M07)."""

    path: str
    frames: tuple[FrameEntry, ...]
    start_offset_s: float
    has_edit_list_offset: bool
    timecode: str | None
    keyframe_indices: tuple[int, ...]

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def frame_at(self, index: int) -> FrameEntry:
        """Return ``FrameEntry`` for 0-based ``index`` or raise ``BadInputError``."""
        if index < 0 or index >= len(self.frames):
            raise BadInputError(
                f"Frame index {index} out of range (0..{max(0, len(self.frames) - 1)})."
            )
        return self.frames[index]

    def nearest_preceding_keyframe(self, index: int) -> FrameEntry:
        """Return the nearest keyframe at or before ``index`` for fast seek."""
        self.frame_at(index)
        if not self.keyframe_indices:
            return self.frames[0]
        pos = bisect.bisect_right(self.keyframe_indices, index) - 1
        if pos < 0:
            return self.frames[0]
        return self.frames[self.keyframe_indices[pos]]


def _opt_float(val: Any) -> float | None:
    if val is None or val == "N/A":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _index_packets_pyav(
    path_arg: str,
) -> list[tuple[float, int, int | None, float | None, float | None, bool]] | None:
    """Index video packets in-process via PyAV ``demux`` (~30x faster than ffprobe JSON)."""
    parsed: list[tuple[float, int, int | None, float | None, float | None, bool]] = []
    try:
        with av.open(path_arg) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            tb = float(stream.time_base) if stream.time_base is not None else 0.0
            for order, pkt in enumerate(container.demux(stream)):
                if pkt.size <= 0:
                    continue
                pts_int = int(pkt.pts) if pkt.pts is not None else None
                pts_t = (float(pts_int) * tb) if (pts_int is not None and tb > 0.0) else None
                dts_t = (float(pkt.dts) * tb) if (pkt.dts is not None and tb > 0.0) else None
                dur_t = (
                    (float(pkt.duration) * tb) if (pkt.duration is not None and tb > 0.0) else None
                )
                ts = pts_t if pts_t is not None else (dts_t if dts_t is not None else float(order))
                parsed.append((ts, order, pts_int, dts_t, dur_t, bool(pkt.is_keyframe)))
    except Exception:
        return None
    return parsed if parsed else None


def build_frame_index(path: str | Path, *, source_info: SourceInfo | None = None) -> FrameIndex:
    """Build a 0-based frame index from packet timestamps (PyAV fast-path, ffprobe fallback)."""
    p = Path(path)
    info = source_info if source_info is not None else probe_source(p)
    path_arg = ffmpeg_path_arg(p)

    has_negative_pts = False
    parsed = _index_packets_pyav(path_arg)
    if parsed is not None:
        has_negative_pts = any(item[0] < 0.0 for item in parsed)
    else:
        res = run_tool(
            "ffprobe",
            [
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_packets",
                "-show_entries",
                "packet=pts,pts_time,dts_time,duration_time,flags",
                "-of",
                "json",
                "-i",
                path_arg,
            ],
            timeout_s=60.0,
        )
        if res.returncode != 0:
            detail = tail_stderr(res.stderr, max_lines=5)
            raise BadInputError(f"Failed to index packets for '{p.name}': {detail}")

        try:
            data = json.loads(res.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadInputError(f"Invalid packet index JSON for '{p.name}': {exc}") from exc

        raw_packets = data.get("packets")
        if not isinstance(raw_packets, list) or not raw_packets:
            raise BadInputError(f"No video packets found in '{p.name}'.")

        parsed = []
        for order, pkt in enumerate(raw_packets):
            if not isinstance(pkt, dict):
                continue
            raw_pts = pkt.get("pts")
            pts_int: int | None = None
            if raw_pts is not None and raw_pts != "N/A":
                try:
                    pts_int = int(raw_pts)
                except (TypeError, ValueError):
                    pts_int = None
            pts_t = _opt_float(pkt.get("pts_time"))
            dts_t = _opt_float(pkt.get("dts_time"))
            dur_t = _opt_float(pkt.get("duration_time"))
            flags = str(pkt.get("flags") or "")
            is_kf = "K" in flags
            ts = pts_t if pts_t is not None else (dts_t if dts_t is not None else float(order))
            if ts < 0.0:
                has_negative_pts = True
            parsed.append((ts, order, pts_int, dts_t, dur_t, is_kf))

    # Presentation order (matches FFmpeg decoded frame index n)
    parsed.sort(key=lambda item: (item[0], item[1]))

    entries: list[FrameEntry] = []
    keyframes: list[int] = []
    for idx, (pts_t, _order, pts_int, dts_t, dur_t, is_kf) in enumerate(parsed):
        entries.append(
            FrameEntry(
                index=idx,
                pts=pts_int,
                pts_time=pts_t,
                dts_time=dts_t,
                duration_s=dur_t,
                is_keyframe=is_kf,
            )
        )
        if is_kf:
            keyframes.append(idx)

    start_offset_s = entries[0].pts_time if entries else 0.0
    has_edit_list_offset = has_negative_pts or abs(start_offset_s) > 1e-3

    logger.info(
        "Indexed %s: %d frames, %d keyframes, start_offset=%.4fs, edit_list=%s, tc=%s",
        p.name,
        len(entries),
        len(keyframes),
        start_offset_s,
        has_edit_list_offset,
        info.timecode,
    )

    return FrameIndex(
        path=str(p),
        frames=tuple(entries),
        start_offset_s=start_offset_s,
        has_edit_list_offset=has_edit_list_offset,
        timecode=info.timecode,
        keyframe_indices=tuple(keyframes),
    )
