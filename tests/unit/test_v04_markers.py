"""P12 marker export tests: timecode math, EDL/XML output, atomic writes."""

from __future__ import annotations

import ast
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from vmt.pipeline.markers import (
    TimelineMarker,
    build_markers,
    export_markers_edl,
    export_markers_xml,
    filter_markers,
    frames_to_timecode,
    nominal_fps,
    render_markers_edl,
    render_markers_xml,
    write_markers_edl,
    write_markers_xml,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_markers() -> list[TimelineMarker]:
    return build_markers(scene_cuts=[48], flicker_frames=[49], locked_frames=[100])


# -- timecode math ----------------------------------------------------------


@pytest.mark.parametrize(
    ("frame", "fps", "expected"),
    [
        (0, 24.0, "00:00:00:00"),
        (23, 23.976, "00:00:00:23"),
        (24, 23.976, "00:00:01:00"),
        (24, 24.0, "00:00:01:00"),
        (25, 25.0, "00:00:01:00"),
        (30, 29.97, "00:00:01:00"),
        (29, 29.97, "00:00:00:29"),
        (60, 30.0, "00:00:02:00"),
        (3661, 60.0, "00:01:01:01"),
        (24 * 3600, 24.0, "01:00:00:00"),
    ],
)
def test_frames_to_timecode_nominal_rates(frame: int, fps: float, expected: str) -> None:
    assert frames_to_timecode(frame, fps) == expected


@pytest.mark.parametrize(
    ("frame", "fps", "start_tc", "expected"),
    [
        (0, 25.0, "01:00:00:00", "01:00:00:00"),
        (25, 25.0, "01:00:00:00", "01:00:01:00"),
        (13, 24.0, "00:00:00:12", "00:00:01:01"),
        (0, 29.97, "01:00:00;00", "01:00:00:00"),
        (0, 24.0, None, "00:00:00:00"),
        (0, 24.0, "", "00:00:00:00"),
    ],
)
def test_frames_to_timecode_honors_start_offset(
    frame: int, fps: float, start_tc: str | None, expected: str
) -> None:
    assert frames_to_timecode(frame, fps, start_tc) == expected


def test_nominal_fps_rounds_fractional_rates() -> None:
    assert nominal_fps(23.976) == 24
    assert nominal_fps(29.97) == 30
    assert nominal_fps(59.94) == 60
    assert nominal_fps(25.0) == 25


@pytest.mark.parametrize(
    ("frame", "fps", "start_tc"),
    [
        (-1, 24.0, None),
        (0, 0.0, None),
        (0, -24.0, None),
        (0, math.nan, None),
        (0, math.inf, None),
        (0, 24.0, "bogus"),
        (0, 24.0, "00:60:00:00"),
        (0, 24.0, "00:00:60:00"),
        (0, 24.0, "00:00:00:24"),
        (0, 24.0, "01:00:00"),
    ],
)
def test_frames_to_timecode_rejects_invalid(frame: int, fps: float, start_tc: str | None) -> None:
    with pytest.raises(ValueError):
        frames_to_timecode(frame, fps, start_tc)


def test_timeline_marker_validation_and_default_color() -> None:
    assert TimelineMarker(frame=1, kind="locked").color == "Green"
    assert TimelineMarker(frame=1, kind="scene_cut").color == "Red"
    with pytest.raises(ValueError):
        TimelineMarker(frame=-1, kind="locked")
    with pytest.raises(ValueError):
        TimelineMarker(frame=0, kind="bogus")  # type: ignore[arg-type]


def test_build_markers_sorts_and_dedupes() -> None:
    markers = build_markers(scene_cuts=[100, 48, 48], flicker_frames=[49], locked_frames=[48])
    assert [(m.frame, m.kind) for m in markers] == [
        (48, "scene_cut"),
        (48, "locked"),
        (49, "flicker"),
        (100, "scene_cut"),
    ]
    assert [m.kind for m in filter_markers(markers, flicker=False)] == [
        "scene_cut",
        "locked",
        "scene_cut",
    ]


# -- EDL --------------------------------------------------------------------


def test_edl_format_and_resolve_marker_lines() -> None:
    text = render_markers_edl(_sample_markers(), 24.0, "00:00:00:00")
    lines = text.splitlines()
    assert lines[0] == "TITLE: VMT Markers"
    assert lines[1] == "FCM: NON-DROP FRAME"
    assert "|C:ResolveColorRed|M:Scene Cut - Frame 48|D:1|" in text
    assert "|C:ResolveColorYellow|M:Flagged Flicker - Frame 49|D:1|" in text
    assert "|C:ResolveColorGreen|M:Locked Keyframe - Frame 100|D:1|" in text
    # Record line for frame 48 at 24 fps NDF: 2 seconds in, 1-frame duration.
    assert "001" in text and "00:00:02:00 00:00:02:01" in text
    assert text.endswith("\n")


def test_edl_sanitizes_pipes_and_newlines_in_names() -> None:
    marker = TimelineMarker(
        frame=5, kind="scene_cut", name="Cut | pipe\nnewline", note="a|b", color="Red"
    )
    text = render_markers_edl([marker], 24.0)
    marker_lines = [line for line in text.splitlines() if line.startswith("|C:")]
    assert len(marker_lines) == 1
    assert marker_lines[0].count("|") == 4
    assert "Cut pipe newline" in marker_lines[0]


# -- XML --------------------------------------------------------------------


def test_xml_parses_and_round_trips_markers() -> None:
    markers = _sample_markers()
    text = render_markers_xml(markers, 25.0, "01:00:00:00")
    root = ET.fromstring(text)
    assert root.tag == "xmeml"
    marker_els = root.findall(".//marker")
    assert [el.findtext("name") for el in marker_els] == [m.name for m in markers]
    assert [el.findtext("comment") for el in marker_els] == [m.note for m in markers]
    assert [el.findtext("in") for el in marker_els] == ["48", "49", "100"]
    assert [el.get("kind") for el in marker_els] == ["scene_cut", "flicker", "locked"]
    assert [el.findtext("timecode") for el in marker_els] == [
        "01:00:01:23",
        "01:00:01:24",
        "01:00:04:00",
    ]
    timebase = root.findtext("./sequence/rate/timebase")
    assert timebase == "25"


def test_xml_escapes_special_characters() -> None:
    marker = TimelineMarker(
        frame=7,
        kind="flicker",
        name='A & B <C> "quoted"',
        note="5 > 3 & 2 < 4",
        color="Yellow",
    )
    text = render_markers_xml([marker], 24.0)
    assert "&amp;" in text and "&lt;" in text
    root = ET.fromstring(text)
    marker_el = root.find(".//marker")
    assert marker_el is not None
    assert marker_el.findtext("name") == 'A & B <C> "quoted"'
    assert marker_el.findtext("comment") == "5 > 3 & 2 < 4"


# -- atomic writes ----------------------------------------------------------


def test_atomic_write_edl_no_partial_leftovers(tmp_path: Path) -> None:
    dest = tmp_path / "nested" / "markers.edl"
    result = write_markers_edl(dest, _sample_markers(), 24.0)
    assert result == dest
    assert dest.is_file()
    assert dest.read_text(encoding="utf-8") == render_markers_edl(_sample_markers(), 24.0)
    assert list(tmp_path.rglob("*.partial")) == []


def test_atomic_write_xml_no_partial_leftovers(tmp_path: Path) -> None:
    dest = tmp_path / "markers.xml"
    write_markers_xml(dest, _sample_markers(), 29.97, "00:00:00:00")
    assert dest.is_file()
    root = ET.fromstring(dest.read_text(encoding="utf-8"))
    assert root.tag == "xmeml"
    assert list(tmp_path.rglob("*.partial")) == []


def test_export_helpers_write_only_when_dest_given(tmp_path: Path) -> None:
    dest = tmp_path / "out.edl"
    text = export_markers_edl(_sample_markers(), 24.0, dest=dest)
    assert dest.read_text(encoding="utf-8") == text
    xml_text = export_markers_xml(_sample_markers(), 24.0)
    assert ET.fromstring(xml_text).tag == "xmeml"
    assert list(tmp_path.rglob("*.partial")) == []


# -- module boundaries ------------------------------------------------------


def test_markers_module_is_pure_python() -> None:
    source = (REPO_ROOT / "src" / "vmt" / "pipeline" / "markers.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden_prefixes = ("PySide6", "torch", "vmt.workers", "vmt.app")
    assert not [m for m in imported if m.startswith(forbidden_prefixes)]


# -- dialog -----------------------------------------------------------------


def _ensure_offscreen_app() -> None:
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        QApplication([])


def test_marker_export_dialog_counts_and_empty_guard() -> None:
    _ensure_offscreen_app()
    from PySide6.QtWidgets import QDialogButtonBox

    from vmt.app.marker_export_dialog import MarkerExportDialog

    dialog = MarkerExportDialog(_sample_markers())
    assert dialog.selected_format() == "edl"
    assert dialog.marker_count() == 3
    assert dialog.count_label.text() == "3 marker(s) selected"

    dialog.flicker_check.setChecked(False)
    assert dialog.marker_count() == 2
    assert dialog.selected_kinds() == ("scene_cut", "locked")
    assert "2 marker(s) selected" in dialog.count_label.text()

    dialog.format_combo.setCurrentIndex(dialog.format_combo.findData("xml"))
    assert dialog.selected_format() == "xml"

    dialog.scene_cuts_check.setChecked(False)
    dialog.locked_check.setChecked(False)
    assert dialog.marker_count() == 0
    ok_button = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok_button is not None and not ok_button.isEnabled()
    dialog._on_accept()
    assert dialog.result() == 0
    dialog.close()
