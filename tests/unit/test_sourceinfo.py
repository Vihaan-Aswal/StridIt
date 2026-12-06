"""Tests for M1-01 source analysis and input compatibility policy (FR-M05, T-F07, P-13)."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from vmt.core.errors import BadInputError
from vmt.pipeline.sourceinfo import probe_source

SAMPLES_DIR = Path(r"D:\Video Masking Project Downloads\footage\samples")
CLIPS_DIR = Path(r"D:\Video Masking Project Downloads\footage\clips")


def _require_ffmpeg() -> None:
    if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
        pytest.skip("ffprobe/ffmpeg not on PATH")


def test_probe_missing_and_empty_files(tmp_path: Path) -> None:
    with pytest.raises(BadInputError, match="Cannot access"):
        probe_source(tmp_path / "does_not_exist.mp4")

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(BadInputError, match="empty"):
        probe_source(empty)


def test_probe_pb13_samples() -> None:
    _require_ffmpeg()
    if not SAMPLES_DIR.exists():
        pytest.skip("PB-13 samples directory not accessible")

    # 1. Odd dimensions sample (PB-13 sample coded 640x360 by libx264)
    odd = probe_source(SAMPLES_DIR / "odd_size_641x361.mp4")
    assert odd.coded_w > 0 and odd.coded_h > 0
    assert (odd.display_w, odd.display_h) == (odd.coded_w, odd.coded_h)
    assert odd.r_frame_rate == "24/1"

    # 2. Multiple video streams
    two = probe_source(SAMPLES_DIR / "two_video_streams.mp4")
    assert two.video_stream_count == 2
    assert "multiple_video_streams" in two.warnings

    # 3. Audio-only -> refuse cleanly
    with pytest.raises(BadInputError, match="No video stream"):
        probe_source(SAMPLES_DIR / "audio_only.m4a")

    # 4. Anamorphic SAR 4:3 (P-13)
    anam = probe_source(SAMPLES_DIR / "anamorphic_sar_4_3.mp4")
    assert (anam.coded_w, anam.coded_h) == (640, 480)
    assert (anam.display_w, anam.display_h) == (640, 480)
    assert anam.sample_aspect_ratio == "4:3"
    assert "anamorphic" in anam.warnings

    # 5. Start offset + timecode
    tc = probe_source(SAMPLES_DIR / "start_offset_itsoffset.mp4")
    assert tc.timecode == "01:00:00:00"
    assert tc.frame_count == 24

    # 6. Corrupt/truncated -> refuse cleanly
    with pytest.raises(BadInputError, match="Unreadable or corrupt"):
        probe_source(SAMPLES_DIR / "corrupt_truncated.mp4")

    # 7. Zero-byte -> refuse cleanly
    with pytest.raises(BadInputError, match="empty"):
        probe_source(SAMPLES_DIR / "zero_byte.mp4")


def test_probe_c12_anamorphic_clip() -> None:
    _require_ffmpeg()
    c12 = CLIPS_DIR / "C12_anamorphic.mp4"
    if not c12.exists():
        pytest.skip("C12_anamorphic.mp4 not accessible")
    info = probe_source(c12)
    assert "anamorphic" in info.warnings
    assert info.display_w == info.coded_w
    assert info.display_h == info.coded_h


def test_probe_non_ascii_and_long_path(
    tmp_path: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    _require_ffmpeg()
    base = synthetic_clip_factory(name="base.mp4", width=160, height=120, fps=24, duration_sec=0.5)

    # Non-ASCII path
    non_ascii_dir = tmp_path / "日本語_café_🚀"
    non_ascii_dir.mkdir(parents=True, exist_ok=True)
    non_ascii_clip = non_ascii_dir / "clip_é.mp4"
    shutil.copy2(base, non_ascii_clip)
    info_na = probe_source(non_ascii_clip)
    assert (info_na.display_w, info_na.display_h) == (160, 120)

    # >260-char path (Windows extended path handling)
    deep = tmp_path
    for i in range(8):
        deep = deep / f"long_segment_{i:02d}_xxxxxxxxxxxxxxxxxxxx"
    # Create using extended path prefix on Windows
    deep_str = "\\\\?\\" + str(deep.resolve())
    Path(deep_str).mkdir(parents=True, exist_ok=True)
    long_clip_str = deep_str + "\\clip_long_name.mp4"
    assert len(str(deep.resolve() / "clip_long_name.mp4")) > 260
    shutil.copy2(base, long_clip_str)
    info_long = probe_source(deep / "clip_long_name.mp4")
    assert (info_long.display_w, info_long.display_h) == (160, 120)
