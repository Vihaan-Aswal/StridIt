"""Integration tests for M2 export pipeline (T-F01, T-F02, T-F04, T-F06, T-F08, T-F09)."""

from __future__ import annotations

import errno
import hashlib
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from vmt.core.errors import (
    DiskFullError,
    ErrorCode,
    MessageKey,
    format_error_for_user,
    format_user_message,
)
from vmt.pipeline.compositing import (
    apply_edge_finishing_f32,
    pack_gbrapf32le,
    srgb_to_linear_f32,
)
from vmt.pipeline.exporter import ExportConfig, ExportSession
from vmt.pipeline.fidelity import verify_fidelity
from vmt.pipeline.presets import MATTE_PRESETS, select_export_frame_rate
from vmt.pipeline.sourceinfo import probe_source

CLIPS_DIR = Path(r"D:\Video Masking Project Downloads\footage\clips")
SAMPLES_DIR = Path(r"D:\Video Masking Project Downloads\footage\samples")
C1_CLIP = CLIPS_DIR / "C1_hair.mp4"
C5_CLIP = CLIPS_DIR / "C5_vfr_rot90.mp4"
C6_CLIP = CLIPS_DIR / "C6_hlg_10bit.mp4"
TIMECODE_CLIP = SAMPLES_DIR / "start_offset_itsoffset.mp4"


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not on PATH")


def _ramp_gray_bytes(w: int, h: int) -> bytes:
    row = np.linspace(0, 255, w, dtype=np.uint8)
    frame = np.tile(row, (h, 1))
    return frame.tobytes()


def _decode_first_gray_frame(path: Path, w: int, h: int) -> np.ndarray:
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(res.stdout, dtype=np.uint8)
    return arr.reshape((h, w))


def test_tf01_all_five_presets_on_c1_and_full_range_levels(tmp_path: Path) -> None:
    _require_ffmpeg()
    if not C1_CLIP.exists():
        pytest.skip("C1_hair.mp4 not accessible")

    info = probe_source(C1_CLIP)
    fps_num, fps_den = select_export_frame_rate(info)
    # Use 24 frames of C1 dimensions for fast, thorough 5-preset verification
    n_frames = min(24, info.frame_count)
    gray_bytes = _ramp_gray_bytes(info.display_w, info.display_h)

    for pid, spec in MATTE_PRESETS.items():
        dest = tmp_path / f"c1_{pid}{spec.extension}"
        cfg = ExportConfig(
            mode="matte",
            preset=pid,
            dest=dest,
            w=info.display_w,
            h=info.display_h,
            fps_num=fps_num,
            fps_den=fps_den,
            frame_count=n_frames,
            timecode=info.timecode,
        )
        if pid == "png16_sequence":
            frame_bytes = (
                np.frombuffer(gray_bytes, dtype=np.uint8).astype(np.uint16) * np.uint16(257)
            ).tobytes()
        elif pid == "exr_sequence":
            frame_bytes = (
                np.frombuffer(gray_bytes, dtype=np.uint8).astype("<f4") * np.float32(1.0 / 255.0)
            ).tobytes()
        elif pid == "exr_rgba_sequence":
            # 16 bytes/px = 4 float32 elements/px.
            frame_bytes = np.zeros(info.display_w * info.display_h * 4, dtype="<f4").tobytes()
        else:
            frame_bytes = gray_bytes
        with ExportSession(cfg) as sess:
            for _ in range(n_frames):
                sess.write_frame(frame_bytes)
            out_path, total_bytes, written = sess.finish()

        assert written == n_frames
        assert total_bytes > 0
        if pid in {"exr_sequence", "exr_rgba_sequence"}:
            assert len(list(out_path.glob("*.exr"))) == n_frames
        report = verify_fidelity(
            info,
            out_path,
            expected_frame_count=n_frames,
            is_sequence=spec.is_sequence,
        )
        assert report.passed, f"{pid} failed fidelity: {report.mismatches}"

        if pid == "prores422hq_gray":
            decoded = _decode_first_gray_frame(out_path, info.display_w, info.display_h)
            assert int(decoded.min()) <= 4
            assert int(decoded.max()) >= 251
        elif pid == "png_sequence":
            png0 = cv2.imread(str(out_path / "00001.png"), cv2.IMREAD_GRAYSCALE)
            assert png0 is not None
            assert int(np.min(png0)) == 0 and int(np.max(png0)) == 255


def test_tf02_vfr_rotated_c5_uses_avg_frame_rate_cr04(tmp_path: Path) -> None:
    _require_ffmpeg()
    if not C5_CLIP.exists():
        pytest.skip("C5_vfr_rot90.mp4 not accessible")

    info = probe_source(C5_CLIP)
    assert info.vfr is True
    assert abs(info.rotation) % 180 == 90
    fps_num, fps_den = select_export_frame_rate(info)

    gray_bytes = _ramp_gray_bytes(info.display_w, info.display_h)
    dest = tmp_path / "c5_matte.mov"
    cfg = ExportConfig(
        mode="matte",
        preset="prores422hq_gray",
        dest=dest,
        w=info.display_w,
        h=info.display_h,
        fps_num=fps_num,
        fps_den=fps_den,
        frame_count=info.frame_count,
    )
    with ExportSession(cfg) as sess:
        for _ in range(info.frame_count):
            sess.write_frame(gray_bytes)
        out_path, _, _ = sess.finish()

    report = verify_fidelity(info, out_path)
    assert report.passed, f"C5 T-F02 failed: {report.mismatches}"


def test_tf09_timecode_carryover_on_prores(tmp_path: Path) -> None:
    _require_ffmpeg()
    if not TIMECODE_CLIP.exists():
        pytest.skip("start_offset_itsoffset.mp4 not accessible")

    info = probe_source(TIMECODE_CLIP)
    assert info.timecode == "01:00:00:00"
    fps_num, fps_den = select_export_frame_rate(info)
    gray_bytes = _ramp_gray_bytes(info.display_w, info.display_h)

    dest = tmp_path / "tc_matte.mov"
    cfg = ExportConfig(
        mode="matte",
        preset="prores422hq_gray",
        dest=dest,
        w=info.display_w,
        h=info.display_h,
        fps_num=fps_num,
        fps_den=fps_den,
        frame_count=info.frame_count,
        timecode=info.timecode,
    )
    with ExportSession(cfg) as sess:
        for _ in range(info.frame_count):
            sess.write_frame(gray_bytes)
        out_path, _, _ = sess.finish()

    report = verify_fidelity(info, out_path, check_timecode=True)
    assert report.passed, f"T-F09 failed: {report.mismatches}"


def test_tf08_range_and_tf04_source_untouched(
    tmp_path: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    _require_ffmpeg()
    src = synthetic_clip_factory(name="src.mp4", width=320, height=180, fps=24, duration_sec=1.0)
    sha_before = hashlib.sha256(src.read_bytes()).hexdigest()

    info = probe_source(src)
    fps_num, fps_den = select_export_frame_rate(info)
    range_count = 10
    gray_bytes = _ramp_gray_bytes(info.display_w, info.display_h)

    dest = tmp_path / "range_matte.mov"
    cfg = ExportConfig(
        mode="matte",
        preset="prores422hq_gray",
        dest=dest,
        w=info.display_w,
        h=info.display_h,
        fps_num=fps_num,
        fps_den=fps_den,
        frame_count=range_count,
    )
    with ExportSession(cfg) as sess:
        for _ in range(range_count):
            sess.write_frame(gray_bytes)
        out_path, _, _ = sess.finish()

    report = verify_fidelity(info, out_path, expected_frame_count=range_count)
    assert report.passed, report.mismatches
    assert hashlib.sha256(src.read_bytes()).hexdigest() == sha_before


def _audio_md5(path: Path) -> str:
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:a",
            "-c:a",
            "copy",
            "-f",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def test_tf06_video_with_matte_composite_and_alpha_audio_copy(tmp_path: Path) -> None:
    _require_ffmpeg()
    src = tmp_path / "src_audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24:duration=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=0.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(src),
        ],
        check=True,
    )
    info = probe_source(src)
    fps_num, fps_den = select_export_frame_rate(info)
    src_audio_md5 = _audio_md5(src)

    # 1. Composite mode (RGB24)
    rgb_bytes = np.full((info.display_h, info.display_w, 3), 100, dtype=np.uint8).tobytes()
    comp_dest = tmp_path / "out_composite.mp4"
    with ExportSession(
        ExportConfig(
            mode="composite",
            preset="prores422hq_gray",
            dest=comp_dest,
            w=info.display_w,
            h=info.display_h,
            fps_num=fps_num,
            fps_den=fps_den,
            frame_count=info.frame_count,
            source_path=src,
            color_tags=info.color.to_dict(),
        )
    ) as sess:
        for _ in range(info.frame_count):
            sess.write_frame(rgb_bytes)
        comp_out, _, _ = sess.finish()

    assert verify_fidelity(info, comp_out).passed
    assert _audio_md5(comp_out) == src_audio_md5

    # 2. Alpha video mode (RGBA32)
    rgba_bytes = np.full((info.display_h, info.display_w, 4), 200, dtype=np.uint8).tobytes()
    alpha_dest = tmp_path / "out_alpha.mov"
    with ExportSession(
        ExportConfig(
            mode="alpha_video",
            preset="prores4444_alpha",
            dest=alpha_dest,
            w=info.display_w,
            h=info.display_h,
            fps_num=fps_num,
            fps_den=fps_den,
            frame_count=info.frame_count,
            source_path=src,
        )
    ) as sess:
        for _ in range(info.frame_count):
            sess.write_frame(rgba_bytes)
        alpha_out, _, _ = sess.finish()

    assert verify_fidelity(info, alpha_out).passed
    assert _audio_md5(alpha_out) == src_audio_md5


def test_tf03_10bit_hlg_warning_and_full_range_export(tmp_path: Path) -> None:
    """T-F03: 10-bit HLG clip emits high_bit_depth + hdr_or_log warnings and exports cleanly."""
    _require_ffmpeg()
    if not C6_CLIP.exists():
        pytest.skip("C6_hlg_10bit.mp4 not accessible")

    info = probe_source(C6_CLIP)
    assert info.bit_depth == 10
    assert "high_bit_depth" in info.warnings
    assert "hdr_or_log" in info.warnings

    fps_num, fps_den = select_export_frame_rate(info)
    gray_bytes = _ramp_gray_bytes(info.display_w, info.display_h)
    dest = tmp_path / "c6_matte.mov"

    with ExportSession(
        ExportConfig(
            mode="matte",
            preset="prores422hq_gray",
            dest=dest,
            w=info.display_w,
            h=info.display_h,
            fps_num=fps_num,
            fps_den=fps_den,
            frame_count=info.frame_count,
        )
    ) as sess:
        for _ in range(info.frame_count):
            sess.write_frame(gray_bytes)
        out_path, _, _ = sess.finish()

    report = verify_fidelity(info, out_path)
    assert report.passed, f"T-F03 failed: {report.mismatches}"
    decoded = _decode_first_gray_frame(out_path, info.display_w, info.display_h)
    assert int(np.min(decoded)) <= 4 and int(np.max(decoded)) >= 251


def test_td03_mid_export_disk_full_cleans_partial(tmp_path: Path) -> None:
    """T-D03: Mid-export ENOSPC raises DiskFullError (E_DISK_FULL) and deletes .partial."""
    _require_ffmpeg()
    w, h, n_frames = 320, 180, 10
    gray_bytes = _ramp_gray_bytes(w, h)
    dest = tmp_path / "disk_full_out.mov"

    class _EnospcStdinProxy:
        def __init__(self, real_stdin: Any) -> None:
            self._real = real_stdin

        def write(self, _data: bytes | bytearray | memoryview) -> int:
            raise OSError(errno.ENOSPC, "No space left on device")

        def flush(self) -> None:
            self._real.flush()

        def close(self) -> None:
            self._real.close()

    cfg = ExportConfig(
        mode="matte",
        preset="prores422hq_gray",
        dest=dest,
        w=w,
        h=h,
        fps_num=24,
        fps_den=1,
        frame_count=n_frames,
    )
    sess = ExportSession(cfg)
    partial = sess.start()
    try:
        sess.write_frame(gray_bytes)
        sess.write_frame(gray_bytes)
        assert sess._proc is not None and sess._proc.stdin is not None
        sess._proc.stdin = _EnospcStdinProxy(sess._proc.stdin)  # type: ignore[assignment]

        with pytest.raises(DiskFullError) as exc_info:
            sess.write_frame(gray_bytes)

        assert exc_info.value.code is ErrorCode.E_DISK_FULL
        assert format_error_for_user(exc_info.value) == format_user_message(
            MessageKey.DISK_FULL_DURING_EXPORT
        )
        assert not partial.exists()
        assert not dest.exists()
    finally:
        sess.abort()


def _ffprobe_exr(path: Path) -> dict[str, str]:
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt",
            "-of",
            "default=noprint_wrappers=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    fields: dict[str, str] = {}
    for line in res.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            fields[key.strip()] = value.strip()
    return fields


def _decode_exr_first_frame(path: Path, pix_fmt: str, w: int, h: int) -> np.ndarray:
    res = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            pix_fmt,
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
        timeout=60,
    )
    return np.frombuffer(res.stdout, dtype="<f4")


def _exr_session(preset: str, dest: Path) -> ExportSession:
    return ExportSession(
        ExportConfig(
            mode="matte",
            preset=preset,
            dest=dest,
            w=16,
            h=8,
            fps_num=24,
            fps_den=1,
            frame_count=3,
        )
    )


def test_exr_sequence_round_trip_float_values(tmp_path: Path) -> None:
    _require_ffmpeg()
    # Controller-equivalent finishing params on uniform alpha 128: identity
    # feather/choke/gamma, so expected center alpha is exactly 128/255 in f32.
    alpha_u8 = np.full((8, 16), 128, dtype=np.uint8)
    alpha_f32 = apply_edge_finishing_f32(alpha_u8, feather_px=0.0, choke_px=0.0, gamma=1.0)
    expected_alpha = float(alpha_f32[4, 8])
    linear_128 = float(srgb_to_linear_f32(np.array([128], dtype=np.uint8))[0])
    rgb_u8 = np.full((8, 16, 3), 128, dtype=np.uint8)
    rgb_lin = srgb_to_linear_f32(rgb_u8)

    cases: list[tuple[str, str, bytes, str]] = [
        (
            "exr_sequence",
            "grayf32le",
            alpha_f32.astype("<f4").tobytes(),
            "gray",
        ),
        (
            "exr_rgba_sequence",
            "gbrapf32le",
            pack_gbrapf32le(rgb_lin, alpha_f32, "straight"),
            "straight",
        ),
        (
            "exr_rgba_sequence",
            "gbrapf32le",
            pack_gbrapf32le(rgb_lin, alpha_f32, "premultiplied"),
            "premultiplied",
        ),
    ]

    for preset, pix_fmt, frame_bytes, label in cases:
        dest = tmp_path / f"out_{label}"
        with _exr_session(preset, dest) as sess:
            for _ in range(3):
                sess.write_frame(frame_bytes)
            out_path, total_bytes, written = sess.finish()
        assert written == 3
        assert total_bytes > 0
        exrs = sorted(out_path.glob("*.exr"))
        assert len(exrs) == 3, f"{label}: expected 3 exr files, got {exrs}"

        probe = _ffprobe_exr(exrs[0])
        assert probe["codec_name"] == "exr", f"{label}: {probe}"
        assert probe["width"] == "16" and probe["height"] == "8", f"{label}: {probe}"
        assert probe["pix_fmt"] == pix_fmt, f"{label}: {probe}"

        raw = _decode_exr_first_frame(exrs[0], pix_fmt, 16, 8)
        if label == "gray":
            plane = raw.reshape((8, 16))
            center = float(plane[4, 8])
            assert abs(center - expected_alpha) < 0.01, f"gray center {center} vs {expected_alpha}"
        else:
            planes = raw.reshape((4, 8, 16))
            g_c, b_c, r_c, a_c = (float(planes[i, 4, 8]) for i in range(4))
            expected_rgb = linear_128 if label == "straight" else linear_128 * expected_alpha
            for name, val in (("G", g_c), ("B", b_c), ("R", r_c)):
                assert abs(val - expected_rgb) < 0.01, (
                    f"{label} {name} center {val} vs expected {expected_rgb}"
                )
            assert abs(a_c - expected_alpha) < 0.01, (
                f"{label} alpha center {a_c} vs {expected_alpha}"
            )
