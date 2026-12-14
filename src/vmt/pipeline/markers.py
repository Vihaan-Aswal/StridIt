"""Timeline marker export for DaVinci Resolve / standard NLEs (P12).

Pure Python: no PySide6, workers, or torch imports. Timecode output is
Non-Drop-Frame (NDF) only (``HH:MM:SS:FF``). Fractional rates such as
23.976 and 29.97 use their nominal integer timebase via ``round(fps)``
(24 and 30); drop-frame counting for 29.97/59.94 is deliberately out of
scope and never invented here.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from vmt.core.atomic import atomic_write_text
from vmt.core.identity import APP_NAME

MarkerKind = Literal["scene_cut", "flicker", "locked"]

MARKER_KINDS: tuple[MarkerKind, ...] = ("scene_cut", "flicker", "locked")

DEFAULT_MARKER_COLORS: dict[MarkerKind, str] = {
    "scene_cut": "Red",
    "flicker": "Yellow",
    "locked": "Green",
}

_KIND_ORDER: dict[MarkerKind, int] = {kind: idx for idx, kind in enumerate(MARKER_KINDS)}
_START_TC_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})[:;](\d{2})$")


@dataclass(frozen=True)
class TimelineMarker:
    """One exportable timeline marker at a 0-based source frame."""

    frame: int
    kind: MarkerKind
    name: str = ""
    note: str = ""
    color: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.frame, bool) or not isinstance(self.frame, int):
            raise ValueError(f"marker frame must be an int, got {self.frame!r}")
        if self.frame < 0:
            raise ValueError(f"marker frame must be >= 0, got {self.frame}")
        if self.kind not in _KIND_ORDER:
            raise ValueError(f"unknown marker kind: {self.kind!r}")
        if not self.color:
            object.__setattr__(self, "color", DEFAULT_MARKER_COLORS[self.kind])


def nominal_fps(fps: float) -> int:
    """Return the integer NDF timebase for ``fps`` via ``round(fps)``."""
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise ValueError(f"fps must be a number, got {fps!r}")
    if not math.isfinite(fps) or float(fps) <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    nominal = int(round(float(fps)))
    if nominal < 1:
        raise ValueError(f"fps must round to a timebase >= 1, got {fps!r}")
    return nominal


def _parse_start_timecode(start_tc: str | None, nominal: int) -> int:
    """Total frames represented by an NDF ``HH:MM:SS:FF`` start timecode."""
    if start_tc is None or start_tc.strip() == "":
        return 0
    match = _START_TC_RE.match(start_tc.strip())
    if match is None:
        raise ValueError(f"invalid start timecode (expected HH:MM:SS:FF): {start_tc!r}")
    hours, minutes, seconds, frames = (int(part) for part in match.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"invalid start timecode minutes/seconds: {start_tc!r}")
    if frames >= nominal:
        raise ValueError(f"start timecode frame {frames} out of range for nominal fps {nominal}")
    return ((hours * 60 + minutes) * 60 + seconds) * nominal + frames


def _format_frames(total: int, nominal: int) -> str:
    frames = total % nominal
    total_seconds = total // nominal
    seconds = total_seconds % 60
    total_minutes = total_seconds // 60
    minutes = total_minutes % 60
    hours = total_minutes // 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{frames:02d}"


def frames_to_timecode(frame: int, fps: float, start_tc: str | None = None) -> str:
    """Format 0-based ``frame`` as NDF ``HH:MM:SS:FF`` honoring ``start_tc``.

    ``start_tc`` is the source timecode of frame 0 (e.g. ``SourceInfo.timecode``);
    ``None``/empty means ``00:00:00:00``. A ``;`` drop-frame separator in the
    input is read as its digits only; output is always NDF with ``:``.
    """
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise ValueError(f"frame must be an int, got {frame!r}")
    if frame < 0:
        raise ValueError(f"frame must be >= 0, got {frame}")
    nominal = nominal_fps(fps)
    total = _parse_start_timecode(start_tc, nominal) + frame
    return _format_frames(total, nominal)


def build_markers(
    scene_cuts: Iterable[int] = (),
    flicker_frames: Iterable[int] = (),
    locked_frames: Iterable[int] = (),
) -> list[TimelineMarker]:
    """Build sorted, de-duplicated markers from the app's frame lists."""
    markers: list[TimelineMarker] = []
    for frame in sorted(set(scene_cuts)):
        markers.append(
            TimelineMarker(
                frame=frame,
                kind="scene_cut",
                name="Scene Cut",
                note=f"Frame {frame}",
            )
        )
    for frame in sorted(set(flicker_frames)):
        markers.append(
            TimelineMarker(
                frame=frame,
                kind="flicker",
                name="Flagged Flicker",
                note=f"Frame {frame}",
            )
        )
    for frame in sorted(set(locked_frames)):
        markers.append(
            TimelineMarker(
                frame=frame,
                kind="locked",
                name="Locked Keyframe",
                note=f"Frame {frame}",
            )
        )
    markers.sort(key=lambda m: (m.frame, _KIND_ORDER[m.kind]))
    return markers


def filter_markers(
    markers: Sequence[TimelineMarker],
    *,
    scene_cuts: bool = True,
    flicker: bool = True,
    locked: bool = True,
) -> list[TimelineMarker]:
    """Return markers whose kind is enabled, preserving sort order."""
    enabled: set[MarkerKind] = set()
    if scene_cuts:
        enabled.add("scene_cut")
    if flicker:
        enabled.add("flicker")
    if locked:
        enabled.add("locked")
    return [m for m in markers if m.kind in enabled]


def _sorted_markers(markers: Sequence[TimelineMarker]) -> list[TimelineMarker]:
    return sorted(markers, key=lambda m: (m.frame, _KIND_ORDER.get(m.kind, 99)))


def _edl_safe(text: str) -> str:
    """Strip EDL-breaking characters (pipe delimiters, newlines)."""
    return " ".join(text.replace("|", " ").replace("\r", " ").replace("\n", " ").split())


def _resolve_color(color: str) -> str:
    cleaned = _edl_safe(color).replace(" ", "")
    return cleaned or "Yellow"


def render_markers_edl(
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
    *,
    title: str | None = None,
) -> str:
    """Render CMX 3600 EDL text with DaVinci Resolve marker lines."""
    nominal = nominal_fps(fps)
    start_frames = _parse_start_timecode(start_tc, nominal)
    heading = _edl_safe(title or "") or f"{APP_NAME} Markers"
    reel = APP_NAME.ljust(8)[:8]
    lines = [
        f"TITLE: {heading}",
        "FCM: NON-DROP FRAME",
        "",
    ]
    for index, marker in enumerate(_sorted_markers(markers), start=1):
        record_in = _format_frames(start_frames + marker.frame, nominal)
        record_out = _format_frames(start_frames + marker.frame + 1, nominal)
        lines.append(
            f"{index:03d}  {reel} V     C        {record_in} {record_out} {record_in} {record_out}"
        )
        name = _edl_safe(marker.name) or marker.kind
        label = name if not marker.note else f"{name} - {_edl_safe(marker.note)}"
        lines.append(f"|C:ResolveColor{_resolve_color(marker.color)}|M:{label}|D:1|")
    return "\n".join(lines) + "\n"


def render_markers_xml(
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
    *,
    sequence_name: str | None = None,
) -> str:
    """Render FCP7 xmeml (Resolve-compatible) XML text via ElementTree."""
    if sequence_name is None:
        sequence_name = f"{APP_NAME} Markers"
    nominal = nominal_fps(fps)
    start_frames = _parse_start_timecode(start_tc, nominal)
    ordered = _sorted_markers(markers)
    duration = max((m.frame for m in ordered), default=0) + 1

    xmeml = ET.Element("xmeml", {"version": "4"})
    sequence = ET.SubElement(xmeml, "sequence")
    ET.SubElement(sequence, "name").text = sequence_name
    ET.SubElement(sequence, "duration").text = str(duration)
    rate = ET.SubElement(sequence, "rate")
    ET.SubElement(rate, "timebase").text = str(nominal)
    ET.SubElement(rate, "ntsc").text = "FALSE"
    media = ET.SubElement(sequence, "media")
    video = ET.SubElement(media, "video")
    track = ET.SubElement(video, "track")

    clipitem = ET.SubElement(track, "clipitem", {"id": "marker-clip-1"})
    ET.SubElement(clipitem, "name").text = sequence_name
    ET.SubElement(clipitem, "in").text = "0"
    ET.SubElement(clipitem, "out").text = str(duration - 1)
    ET.SubElement(clipitem, "start").text = "0"
    ET.SubElement(clipitem, "end").text = str(duration)
    clip_rate = ET.SubElement(clipitem, "rate")
    ET.SubElement(clip_rate, "timebase").text = str(nominal)
    ET.SubElement(clip_rate, "ntsc").text = "FALSE"

    markers_el = ET.SubElement(clipitem, "markers")
    for idx, marker in enumerate(ordered, start=1):
        marker_el = ET.SubElement(
            markers_el,
            "marker",
            {"id": f"marker-{idx}", "kind": marker.kind, "color": marker.color},
        )
        ET.SubElement(marker_el, "name").text = marker.name or marker.kind
        ET.SubElement(marker_el, "comment").text = marker.note
        ET.SubElement(marker_el, "in").text = str(marker.frame)
        ET.SubElement(marker_el, "out").text = str(marker.frame)
        ET.SubElement(marker_el, "start").text = str(start_frames + marker.frame)
        ET.SubElement(marker_el, "end").text = str(start_frames + marker.frame + 1)
        ET.SubElement(marker_el, "timecode").text = frames_to_timecode(marker.frame, fps, start_tc)
        marker_rate = ET.SubElement(marker_el, "rate")
        ET.SubElement(marker_rate, "timebase").text = str(nominal)
        ET.SubElement(marker_rate, "ntsc").text = "FALSE"

    ET.indent(xmeml, space="  ")
    return ET.tostring(xmeml, encoding="unicode", xml_declaration=True) + "\n"


def format_markers_edl(
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
) -> str:
    """Alias for :func:`render_markers_edl` returning EDL text only."""
    return render_markers_edl(markers, fps, start_tc)


def format_markers_xml(
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
) -> str:
    """Alias for :func:`render_markers_xml` returning XML text only."""
    return render_markers_xml(markers, fps, start_tc)


def export_markers_edl(
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
    dest: Path | None = None,
) -> str:
    """Render EDL text; atomically write it to ``dest`` when given."""
    text = render_markers_edl(markers, fps, start_tc)
    if dest is not None:
        atomic_write_text(Path(dest), text, encoding="utf-8")
    return text


def export_markers_xml(
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
    dest: Path | None = None,
) -> str:
    """Render XML text; atomically write it to ``dest`` when given."""
    text = render_markers_xml(markers, fps, start_tc)
    if dest is not None:
        atomic_write_text(Path(dest), text, encoding="utf-8")
    return text


def write_markers_edl(
    dest: Path,
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
) -> Path:
    """Atomically write CMX 3600 EDL for ``markers`` to ``dest``."""
    export_markers_edl(markers, fps, start_tc, dest=Path(dest))
    return Path(dest)


def write_markers_xml(
    dest: Path,
    markers: Sequence[TimelineMarker],
    fps: float,
    start_tc: str | None = None,
) -> Path:
    """Atomically write Resolve/FCP XML for ``markers`` to ``dest``."""
    export_markers_xml(markers, fps, start_tc, dest=Path(dest))
    return Path(dest)
