"""Tests for M1-02 frame timing index (FR-M07)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from vmt.pipeline.timing import build_frame_index

SAMPLES_DIR = Path(r"D:\Video Masking Project Downloads\footage\samples")


def _ffmpeg_decoded_frame_count(path: Path) -> int:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(res.stdout.strip())


def test_frame_index_matches_ffmpeg_across_pb13_samples() -> None:
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe not on PATH")
    if not SAMPLES_DIR.exists():
        pytest.skip("PB-13 samples directory not accessible")

    valid_samples = [
        "odd_size_641x361.mp4",
        "two_video_streams.mp4",
        "anamorphic_sar_4_3.mp4",
        "start_offset_itsoffset.mp4",
    ]
    for name in valid_samples:
        clip = SAMPLES_DIR / name
        idx = build_frame_index(clip)
        expected = _ffmpeg_decoded_frame_count(clip)
        assert idx.frame_count == expected, f"{name}: {idx.frame_count} != {expected}"
        assert idx.frames[0].index == 0
        assert idx.frames[-1].index == expected - 1

    # Verify start_offset_itsoffset.mp4 captures non-zero start offset & timecode
    tc_idx = build_frame_index(SAMPLES_DIR / "start_offset_itsoffset.mp4")
    assert tc_idx.start_offset_s >= 2.4
    assert tc_idx.has_edit_list_offset is True
    assert tc_idx.timecode == "01:00:00:00"
