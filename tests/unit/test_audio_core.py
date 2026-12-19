"""Stage 2A bounded PyAV audio decoder tests (P12, FR-M04).

Clips are generated with the bundled FFmpeg into tmp dirs: a 2 s MP4 whose
audio is mono 44100 Hz AAC (440 Hz for 1 s, then 880 Hz), a video-only MP4,
and a timestamp-shifted copy with non-zero stream ``start_time``.
"""

from __future__ import annotations

import ast
import hashlib
import math
import subprocess
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from stridit.core.errors import FfmpegError
from stridit.pipeline.audio import (
    MAX_READ_FRAMES,
    AudioTrackReader,
)
from stridit.pipeline.ffmpeg_utils import find_executable, windows_creationflags

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_MODULE = REPO_ROOT / "src" / "stridit" / "pipeline" / "audio.py"
TARGET_RATE = 48000


def _ffmpeg() -> str:
    try:
        return find_executable("ffmpeg")
    except FfmpegError:
        pytest.skip("ffmpeg not found via bundled finder; source scripts/dev_env.ps1")


def _run_ffmpeg(args: list[str]) -> None:
    subprocess.run(
        [_ffmpeg(), *args],
        check=True,
        capture_output=True,
        creationflags=windows_creationflags(),
    )


def _make_tone_clip(out: Path) -> Path:
    _run_ffmpeg(
        [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=10:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1:sample_rate=44100",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=1:sample_rate=44100",
            "-filter_complex",
            "[1:a][2:a]concat=n=2:v=0:a=1[a]",
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(out),
        ]
    )
    return out


def _make_video_only_clip(out: Path) -> Path:
    _run_ffmpeg(
        [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x64:rate=10:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            str(out),
        ]
    )
    return out


def _make_shifted_clip(src: Path, out: Path) -> Path:
    _run_ffmpeg(
        [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-c",
            "copy",
            "-output_ts_offset",
            "1.5",
            str(out),
        ]
    )
    return out


@pytest.fixture(scope="module")
def tone_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_tone_clip(tmp_path_factory.mktemp("audio") / "tone.mp4")


@pytest.fixture(scope="module")
def video_only_clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_video_only_clip(tmp_path_factory.mktemp("audio") / "silent_video.mp4")


@pytest.fixture(scope="module")
def shifted_clip(tone_clip: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_shifted_clip(tone_clip, tmp_path_factory.mktemp("audio") / "shifted.mp4")


def _rms(pcm: NDArray[np.int16]) -> float:
    if pcm.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2)))


def _estimate_freq(pcm: NDArray[np.int16]) -> float:
    mono = pcm[:, 0].astype(np.float64)
    if mono.size < 2:
        return 0.0
    crossings = int(np.count_nonzero(np.signbit(mono[1:]) != np.signbit(mono[:-1])))
    return crossings / (2.0 * (mono.size / TARGET_RATE))


def _read_seconds(reader: AudioTrackReader, seconds: float) -> NDArray[np.int16]:
    want = int(seconds * TARGET_RATE)
    chunks: list[NDArray[np.int16]] = []
    got = 0
    while got < want:
        chunk = reader.read_pcm(4800)
        if chunk.shape[0] == 0:
            break
        chunks.append(chunk)
        got += chunk.shape[0]
    if not chunks:
        return np.empty((0, 2), dtype=np.int16)
    return np.concatenate(chunks)


def _read_all(reader: AudioTrackReader) -> NDArray[np.int16]:
    chunks: list[NDArray[np.int16]] = []
    while True:
        chunk = reader.read_pcm(48000)
        if chunk.shape[0] == 0:
            break
        chunks.append(chunk)
    if not chunks:
        return np.empty((0, 2), dtype=np.int16)
    return np.concatenate(chunks)


def test_info_and_pcm_normalization(tone_clip: Path) -> None:
    with AudioTrackReader(tone_clip) as reader:
        info = reader.info
        assert info.has_audio is True
        assert info.sample_rate == 44100
        assert info.channels == 1
        assert info.codec_name == "aac"
        assert info.duration_s == pytest.approx(2.0, abs=0.2)

        pcm = _read_all(reader)
        assert pcm.dtype == np.int16
        assert pcm.ndim == 2 and pcm.shape[1] == 2
        assert pcm.shape[0] == pytest.approx(TARGET_RATE * 2, abs=2400)
        assert _rms(pcm) > 500.0
        # Mono source upmixed identically to both stereo channels.
        assert np.allclose(pcm[:, 0], pcm[:, 1], atol=1)
        # EOF is stable: further reads are empty, never an exception.
        assert reader.read_pcm(4800).shape == (0, 2)


def test_seek_accuracy_by_tone_frequency(tone_clip: Path) -> None:
    with AudioTrackReader(tone_clip) as reader:
        assert reader.seek(0.25) == pytest.approx(0.25)
        first = _read_seconds(reader, 0.4)
        assert _estimate_freq(first) == pytest.approx(440.0, abs=40.0)
        assert reader.position_s == pytest.approx(0.65, abs=0.12)

        assert reader.seek(1.25) == pytest.approx(1.25)
        second = _read_seconds(reader, 0.4)
        assert _estimate_freq(second) == pytest.approx(880.0, abs=60.0)
        assert reader.position_s == pytest.approx(1.65, abs=0.12)

        # Seeking near the end leaves only the tail, still at 880 Hz.
        reader.seek(1.9)
        tail = _read_all(reader)
        assert 0 < tail.shape[0] < TARGET_RATE // 5
        assert _estimate_freq(tail) == pytest.approx(880.0, abs=80.0)

        # Seeking backwards again restores the 440 Hz segment.
        reader.seek(0.1)
        again = _read_seconds(reader, 0.3)
        assert _estimate_freq(again) == pytest.approx(440.0, abs=40.0)


def test_seek_non_finite_and_negative_clamps_safely(tone_clip: Path) -> None:
    with AudioTrackReader(tone_clip) as reader:
        assert reader.seek(math.nan) == 0.0
        assert reader.seek(-math.inf) == 0.0
        assert reader.seek(-5.0) == 0.0
        pcm = _read_seconds(reader, 0.2)
        assert pcm.shape[0] > 0
        assert _estimate_freq(pcm) == pytest.approx(440.0, abs=40.0)
        end_target = reader.seek(math.inf)
        assert end_target == pytest.approx(reader.info.duration_s)
        assert reader.seek(0.0) == 0.0
        assert reader.read_pcm(4800).shape[0] > 0


def test_nonzero_start_time_shifted_clip(shifted_clip: Path) -> None:
    with AudioTrackReader(shifted_clip) as reader:
        assert reader.info.has_audio is True
        # Duration is stream-relative (~2 s), not inflated by the 1.5 s offset.
        assert reader.info.duration_s == pytest.approx(2.0, abs=0.25)
        reader.seek(0.25)
        head = _read_seconds(reader, 0.4)
        assert _rms(head) > 500.0
        assert _estimate_freq(head) == pytest.approx(440.0, abs=40.0)
        reader.seek(1.25)
        later = _read_seconds(reader, 0.4)
        assert _estimate_freq(later) == pytest.approx(880.0, abs=60.0)


def test_video_only_fallback(video_only_clip: Path) -> None:
    with AudioTrackReader(video_only_clip) as reader:
        info = reader.info
        assert info.has_audio is False
        assert info.sample_rate == 0
        assert info.channels == 0
        assert info.duration_s == 0.0
        assert info.codec_name == ""
        pcm = reader.read_pcm(4800)
        assert pcm.shape == (0, 2) and pcm.dtype == np.int16
        assert reader.seek(1.0) == 0.0
        assert reader.position_s == 0.0


def test_corrupt_and_missing_never_crash(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"this is not a media file" * 16)
    for path in (garbage, tmp_path / "missing.mp4"):
        with AudioTrackReader(path) as reader:
            assert reader.info.has_audio is False
            assert reader.read_pcm(4800).shape == (0, 2)
            assert reader.seek(0.5) == 0.0


def test_read_only_integrity_and_no_new_files(tmp_path: Path) -> None:
    clip = _make_tone_clip(tmp_path / "probe.mp4")
    digest_before = hashlib.sha256(clip.read_bytes()).hexdigest()
    listing_before = {
        p.relative_to(tmp_path): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(tmp_path.rglob("*"))
        if p.is_file()
    }

    with AudioTrackReader(clip) as reader:
        reader.seek(0.5)
        _read_seconds(reader, 0.2)
        _read_all(reader)

    assert hashlib.sha256(clip.read_bytes()).hexdigest() == digest_before
    listing_after = {
        p.relative_to(tmp_path): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(tmp_path.rglob("*"))
        if p.is_file()
    }
    assert listing_after == listing_before
    assert list(tmp_path.rglob("*.partial")) == []


def test_read_guards_and_close_is_terminal(tone_clip: Path) -> None:
    reader = AudioTrackReader(tone_clip)
    try:
        for bad in (0, -1, MAX_READ_FRAMES + 1):
            with pytest.raises(ValueError):
                reader.read_pcm(bad)
        with pytest.raises(ValueError):
            reader.read_pcm(cast(int, 1.5))
        with pytest.raises(ValueError):
            reader.read_pcm(cast(int, True))
        assert reader.read_pcm(1).shape == (1, 2)
    finally:
        reader.close()
    reader.close()  # idempotent
    assert reader.read_pcm(4800).shape == (0, 2)


def test_audio_module_has_no_forbidden_imports() -> None:
    tree = ast.parse(AUDIO_MODULE.read_text(encoding="utf-8"), filename=str(AUDIO_MODULE))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    forbidden = (
        "PySide6",
        "torch",
        "stridit.workers",
        "stridit.app",
        "edgetam",
        "sam2",
        "matanyone2",
    )
    for mod in imported:
        assert not any(mod == f or mod.startswith(f"{f}.") for f in forbidden), mod
    assert "av" in imported and "numpy" in imported
