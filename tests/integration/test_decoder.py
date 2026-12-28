"""Integration tests for M1-04 frame-accurate seek and full-res decode (T-F05)."""

from __future__ import annotations

import hashlib
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from stridit.pipeline.decoder import FrameDecoder

CLIPS_DIR = Path(r".stridit_dev\fixtures\clips")
C9_CLIP = CLIPS_DIR / "C9_person_1080p.mp4"
C5_ROT_CLIP = CLIPS_DIR / "C5_vfr_rot90.mp4"


def _ffmpeg_frame_md5(path: Path, frame_idx: int) -> str:
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"select=eq(n\\,{frame_idx})",
            "-fps_mode",
            "passthrough",
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip().removeprefix("MD5=").strip().lower()


def test_tf05_50_random_frames_exact_md5_match(synthetic_mp4_session: Path) -> None:
    """T-F05: Up to 50 random frame indices match FFmpeg reference byte-for-byte."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    clip = C9_CLIP if C9_CLIP.exists() else synthetic_mp4_session

    rng = random.Random(2026)
    with FrameDecoder(clip) as dec:
        count = dec.frame_index.frame_count
        sample_n = min(50, count)
        indices = rng.sample(range(count), sample_n)
        for i in indices:
            frame = dec.decode_frame(i)
            assert frame.shape == (dec.source_info.display_h, dec.source_info.display_w, 3)
            got_md5 = hashlib.md5(frame.tobytes()).hexdigest()
            ref_md5 = _ffmpeg_frame_md5(clip, i)
            assert got_md5 == ref_md5, f"Frame {i}: {got_md5} != {ref_md5}"


def test_decoder_auto_rotates_to_displayed_dimensions(synthetic_rot90_mp4_session: Path) -> None:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    clip = C5_ROT_CLIP if C5_ROT_CLIP.exists() else synthetic_rot90_mp4_session

    with FrameDecoder(clip) as dec:
        assert abs(dec.source_info.rotation) % 180 == 90
        frame = dec.decode_frame(0)
        assert frame.shape == (dec.source_info.display_h, dec.source_info.display_w, 3)
        assert dec.source_info.display_w == dec.source_info.coded_h
        assert dec.source_info.display_h == dec.source_info.coded_w
