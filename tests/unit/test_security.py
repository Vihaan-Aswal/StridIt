"""Security & untrusted-media argument construction tests (M6A-09, FR-M05)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from stridit.core.errors import BadInputError
from stridit.pipeline.decoder import FrameDecoder
from stridit.pipeline.exporter import ExportConfig, ExportSession, build_ffmpeg_command
from stridit.pipeline.ffmpeg_utils import ffmpeg_path_arg, run_tool
from stridit.pipeline.sourceinfo import probe_source


def test_ffmpeg_path_arg_rejects_nul_and_resolves_leading_dash() -> None:
    with pytest.raises(BadInputError, match="NUL"):
        ffmpeg_path_arg("clip\x00.mp4")

    for name in ("-evil.mp4", "--version.mp4", "-f lavfi.mp4"):
        arg = ffmpeg_path_arg(name)
        assert not arg.startswith("-")
        assert os.path.isabs(arg) or arg.startswith("\\\\?\\")


def test_build_ffmpeg_command_sanitizes_metadata_and_escapes_percent(tmp_path: Path) -> None:
    import pytest

    from stridit.core.errors import FfmpegError
    from stridit.pipeline.ffmpeg_utils import find_executable

    try:
        find_executable("ffmpeg")
    except FfmpegError:
        pytest.skip("ffmpeg not available on runner")
    dest_dir = tmp_path / "clip%20name_seq"
    cfg = ExportConfig(
        mode="matte",
        preset="png_sequence",
        dest=dest_dir,
        w=64,
        h=64,
        fps_num=24,
        fps_den=1,
        frame_count=2,
        timecode="-vf evil;calc",
        color_tags={
            "range": "-f",
            "matrix": "bt709;evil",
            "transfer": "bt709",
            "primaries": "bt709",
        },
    )
    cmd = build_ffmpeg_command(cfg, dest_dir)
    assert "-timecode" not in cmd
    assert any("%%20name_seq/%05d.png" in part for part in cmd)

    comp_cfg = ExportConfig(
        mode="composite",
        preset="composite",
        dest=tmp_path / "-out.mp4",
        w=64,
        h=64,
        fps_num=24,
        fps_den=1,
        frame_count=2,
        source_path=tmp_path / "-evil.mp4",
        color_tags={
            "range": "-bad",
            "matrix": "bt709;rm",
            "transfer": "bt709",
            "primaries": "bt709",
        },
    )
    comp_cmd = build_ffmpeg_command(comp_cfg, tmp_path / "-out.partial.mp4", use_nvenc=False)
    assert "-color_range" not in comp_cmd
    assert "-colorspace" not in comp_cmd
    assert "-color_trc" in comp_cmd
    assert "-color_primaries" in comp_cmd
    # Output path must be absolute (never starting with '-')
    assert not comp_cmd[-1].startswith("-")


def test_leading_dash_unicode_quotes_media_roundtrip(tmp_path: Path) -> None:
    """Real FFmpeg/FFprobe/PyAV round-trip on a filename starting with '-' + quotes + Unicode."""
    import pytest

    from stridit.core.errors import FfmpegError
    from stridit.pipeline.ffmpeg_utils import find_executable

    try:
        find_executable("ffmpeg")
    except FfmpegError:
        pytest.skip("ffmpeg not available on runner")
    weird_src = tmp_path / "-evil 'quote' 日本語.mp4"
    res = run_tool(
        "ffmpeg",
        [
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=64x64:r=24:d=0.25",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            ffmpeg_path_arg(weird_src),
        ],
        timeout_s=30.0,
    )
    assert res.returncode == 0, res.stderr.decode("utf-8", errors="replace")
    assert weird_src.is_file()

    info = probe_source(weird_src)
    assert info.display_w == 64
    assert info.display_h == 64
    assert info.frame_count >= 5

    with FrameDecoder(weird_src, source_info=info) as dec:
        frame = dec.decode_frame(0)
        assert frame.shape == (64, 64, 3)

    weird_out = tmp_path / "-matte 'out' 日本語.mov"
    cfg = ExportConfig(
        mode="matte",
        preset="prores422hq_gray",
        dest=weird_out,
        w=64,
        h=64,
        fps_num=24,
        fps_den=1,
        frame_count=4,
        overwrite=True,
    )
    matte_bytes = np.full((64, 64), 255, dtype=np.uint8).tobytes()
    with ExportSession(cfg) as sess:
        for _ in range(4):
            sess.write_frame(matte_bytes)
        sess.finish()
    assert weird_out.is_file()
    out_info = probe_source(weird_out)
    assert out_info.display_w == 64
    assert out_info.display_h == 64
