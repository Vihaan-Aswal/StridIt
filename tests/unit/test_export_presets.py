"""Unit tests for M2-01/04/06/07/09 export presets, preflight, and fidelity verifier."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from stridit.core.config import VALID_MATTE_PRESETS
from stridit.core.errors import BadInputError, DiskFullError
from stridit.pipeline.fidelity import verify_fidelity
from stridit.pipeline.presets import (
    MATTE_PRESETS,
    check_free_space,
    default_output_name,
    estimate_export,
    select_export_frame_rate,
    validate_destination,
)
from stridit.pipeline.sourceinfo import probe_source


def test_matte_presets_match_config_catalogue() -> None:
    assert set(MATTE_PRESETS.keys()) == set(VALID_MATTE_PRESETS)


def test_select_export_frame_rate_cr04_cfr_vs_vfr() -> None:
    cfr = {"vfr": False, "r_frame_rate": "24000/1001", "avg_frame_rate": "24000/1001"}
    assert select_export_frame_rate(cfr) == (24000, 1001)

    vfr = {"vfr": True, "r_frame_rate": "60/1", "avg_frame_rate": "11520/239"}
    assert select_export_frame_rate(vfr) == (11520, 239)


def test_estimate_export_and_default_output_name() -> None:
    for pid in MATTE_PRESETS:
        est = estimate_export(pid, 1920, 1080, 48, fps=24.0)
        assert est.bytes_est > 0
        assert est.seconds_est > 0.0

    assert (
        default_output_name(Path("clip.mp4"), "prores422hq_gray")
        == "clip_matte_prores422hq_gray.mov"
    )
    assert default_output_name(Path("clip.mp4"), "png_sequence") == "clip_matte_png_sequence"
    assert default_output_name(Path("clip.mp4"), "ffv1_gray") == "clip_matte_ffv1_gray.mkv"
    assert default_output_name(Path("clip.mp4"), "x264_preview") == "clip_matte_x264_preview.mp4"
    assert (
        default_output_name(Path("clip.mp4"), "prores422hq_gray", mode="composite")
        == "clip_composite.mp4"
    )


def test_validate_destination_overwrite_and_source_protection(tmp_path: Path) -> None:
    src = tmp_path / "source.mp4"
    src.write_bytes(b"src")

    with pytest.raises(BadInputError, match="source video"):
        validate_destination(src, source_path=src, overwrite=True)

    existing = tmp_path / "out.mov"
    existing.write_bytes(b"old")
    with pytest.raises(BadInputError, match="already exists"):
        validate_destination(existing, source_path=src, overwrite=False)

    validate_destination(existing, source_path=src, overwrite=True)


def test_check_free_space_blocks_and_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _Usage:
        def __init__(self, free: int) -> None:
            self.total = 10 * 1024**3
            self.used = self.total - free
            self.free = free

    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(2 * 1024**3))
    # 2 GB free, 1 GB reserve -> 1.5 GB fails
    with pytest.raises(DiskFullError, match="free"):
        check_free_space(tmp_path, int(1.5 * 1024**3))

    # 900 MB with 0 reserve -> > 80% of 1 GB triggers warning
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _Usage(1000 * 1024**2))
    res = check_free_space(tmp_path, 900 * 1024**2, reserve_bytes=0)
    assert res.ok is True
    assert res.warning is not None and "80%" in res.warning


def test_verify_fidelity_flags_mismatched_file(
    tmp_path: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    if shutil.which("ffprobe") is None:
        pytest.skip("ffprobe not on PATH")
    src = synthetic_clip_factory(name="src.mp4", width=320, height=180, fps=24, duration_sec=1.0)
    wrong = synthetic_clip_factory(name="wrong.mp4", width=160, height=90, fps=30, duration_sec=0.5)
    info = probe_source(src)
    report = verify_fidelity(info, wrong)
    assert report.passed is False
    assert any("frame_count mismatch" in m for m in report.mismatches)
    assert any("size mismatch" in m for m in report.mismatches)
    assert any("fps mismatch" in m for m in report.mismatches)
