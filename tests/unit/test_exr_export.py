"""Unit tests for v0.4 EXR float helpers: sRGB EOTF, float decontamination, gbrapf32le packing."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stridit.core.config import VALID_MATTE_PRESETS
from stridit.core.errors import BadInputError
from stridit.pipeline.compositing import (
    estimate_foreground_rgb_f32,
    pack_gbrapf32le,
    srgb_to_linear_f32,
)
from stridit.pipeline.exporter import (
    ExportConfig,
    ExportSession,
    build_ffmpeg_command,
    compute_partial_path,
)
from stridit.pipeline.presets import MATTE_PRESETS


def _srgb_eotf(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def test_srgb_to_linear_f32_values_and_clamping() -> None:
    u8 = np.array([[0, 128, 255]], dtype=np.uint8)
    out_u8 = srgb_to_linear_f32(u8)
    assert out_u8.dtype == np.float32
    assert out_u8.shape == u8.shape
    assert float(out_u8[0, 0]) == 0.0
    assert float(out_u8[0, 2]) == 1.0
    assert abs(float(out_u8[0, 1]) - _srgb_eotf(128 / 255.0)) < 1e-6
    assert abs(float(out_u8[0, 1]) - 0.2159) < 1e-4

    floats = np.array([[0.5, 0.02, 1.5, -0.5, np.nan, np.inf, -np.inf]], dtype=np.float32)
    out_f = srgb_to_linear_f32(floats)
    assert out_f.dtype == np.float32
    assert np.all(np.isfinite(out_f))
    assert abs(float(out_f[0, 0]) - 0.21404114) < 1e-6
    assert abs(float(out_f[0, 1]) - (0.02 / 12.92)) < 1e-7
    assert float(out_f[0, 2]) == 1.0  # clamped from above 1.0
    assert float(out_f[0, 3]) == 0.0  # clamped from below 0.0
    assert float(out_f[0, 4]) == 0.0  # NaN sanitized
    assert float(out_f[0, 5]) == 1.0  # +Inf sanitized
    assert float(out_f[0, 6]) == 0.0  # -Inf sanitized


def _unpack_gbra(data: bytes) -> tuple[list[float], list[float], list[float], list[float]]:
    vals = struct.unpack(f"<{len(data) // 4}f", data)
    n = len(vals) // 4
    return (
        list(vals[0:n]),
        list(vals[n : 2 * n]),
        list(vals[2 * n : 3 * n]),
        list(vals[3 * n : 4 * n]),
    )


def _tiny_rgb_alpha() -> tuple[np.ndarray, np.ndarray]:
    # 1x2 image: px0 (R,G,B)=(0.6,0.2,0.4) alpha 0.5; px1 RGB arbitrary alpha 0.
    rgb = np.array([[[0.6, 0.2, 0.4], [0.9, 0.8, 0.7]]], dtype=np.float32)
    alpha = np.array([[0.5, 0.0]], dtype=np.float32)
    return rgb, alpha


def test_pack_gbrapf32le_straight_compensates_ffmpeg_premultiply() -> None:
    rgb, alpha = _tiny_rgb_alpha()
    g, b, r, a = _unpack_gbra(pack_gbrapf32le(rgb, alpha, alpha_mode="straight"))
    # Straight stored = RGB; ffmpeg premultiplies on encode, so feed = stored/alpha.
    assert g == pytest.approx([0.4, 0.0], abs=1e-6)
    assert b == pytest.approx([0.8, 0.0], abs=1e-6)
    assert r == pytest.approx([1.2, 0.0], abs=1e-6)  # no upper clamp on feed
    assert a == pytest.approx([0.5, 0.0], abs=1e-6)  # alpha never EOTF'd


def test_pack_gbrapf32le_premultiplied_feed_equals_stored_rgb() -> None:
    rgb, alpha = _tiny_rgb_alpha()
    g, b, r, a = _unpack_gbra(pack_gbrapf32le(rgb, alpha, alpha_mode="premultiplied"))
    # Premultiplied stored = RGB*alpha; feed = stored/alpha = RGB (px1 alpha=0 -> 0).
    assert g == pytest.approx([0.2, 0.0], abs=1e-6)
    assert b == pytest.approx([0.4, 0.0], abs=1e-6)
    assert r == pytest.approx([0.6, 0.0], abs=1e-6)
    assert a == pytest.approx([0.5, 0.0], abs=1e-6)


def test_pack_gbrapf32le_validation() -> None:
    rgb, alpha = _tiny_rgb_alpha()
    with pytest.raises(BadInputError):
        pack_gbrapf32le(rgb, alpha, alpha_mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(BadInputError):
        pack_gbrapf32le(rgb, np.zeros((2, 2), dtype=np.float32), alpha_mode="straight")
    with pytest.raises(BadInputError):
        pack_gbrapf32le(np.zeros((1, 2), dtype=np.float32), alpha, alpha_mode="straight")


def test_pack_gbrapf32le_near_zero_alpha_and_nonfinite_stability() -> None:
    # px0: tiny Gaussian tail alpha=1e-5 (< 1e-4 floor) -> zeroed feed (no 100000x spike).
    # px1: valid 8-bit 1/255 alpha -> exact finite straight compensation.
    # px2: NaN/Inf in RGB and alpha -> sanitized to finite 0.0.
    rgb = np.array(
        [[[0.5, 0.5, 0.5], [0.5, 0.25, 0.125], [np.nan, np.inf, -np.inf]]],
        dtype=np.float32,
    )
    alpha = np.array([[1e-5, 1.0 / 255.0, np.nan]], dtype=np.float32)
    g, b, r, a = _unpack_gbra(pack_gbrapf32le(rgb, alpha, alpha_mode="straight"))
    assert all(np.isfinite(v) for v in (*g, *b, *r, *a))
    assert (g[0], b[0], r[0]) == (0.0, 0.0, 0.0)
    assert r[1] == pytest.approx(0.5 * 255.0, rel=1e-4)
    assert g[1] == pytest.approx(0.25 * 255.0, rel=1e-4)
    assert b[1] == pytest.approx(0.125 * 255.0, rel=1e-4)
    assert (g[2], b[2], r[2], a[2]) == (0.0, 0.0, 0.0, 0.0)

    # Premultiplied mode also sanitizes NaN/Inf and never divides by tiny alpha.
    g_p, b_p, r_p, a_p = _unpack_gbra(pack_gbrapf32le(rgb, alpha, alpha_mode="premultiplied"))
    assert all(np.isfinite(v) for v in (*g_p, *b_p, *r_p, *a_p))
    assert r_p[0] == pytest.approx(0.5, abs=1e-6)
    assert (g_p[2], b_p[2], r_p[2], a_p[2]) == (0.0, 0.0, 0.0, 0.0)


def test_estimate_foreground_rgb_f32_smoke() -> None:
    h, w = 120, 120
    fg_true = np.zeros((h, w, 3), dtype=np.float32)
    fg_true[:, :, 0] = 220.0  # red subject
    bg_true = np.zeros((h, w, 3), dtype=np.float32)
    bg_true[:, :, 1] = 240.0  # bright green background

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[30:90, 30:90] = 1.0
    alpha[24:30, 30:90] = 0.5  # semi-transparent edge band
    alpha[90:96, 30:90] = 0.5

    comp = np.clip(
        alpha[:, :, None] * fg_true + (1.0 - alpha[:, :, None]) * bg_true, 0, 255
    ).astype(np.uint8)
    out = estimate_foreground_rgb_f32(comp, alpha)

    assert out.dtype == np.float32
    assert out.shape == (h, w, 3)
    assert float(np.min(out)) >= 0.0 and float(np.max(out)) <= 1.0

    edge_mask = (alpha > 0.4) & (alpha < 0.6)
    raw_green = float(comp[edge_mask, 1].mean()) / 255.0
    clean_green = float(out[edge_mask, 1].mean())
    assert clean_green < raw_green * 0.5, (
        f"Expected green fringe drop: {raw_green} -> {clean_green}"
    )

    interior = comp[40:80, 40:80].astype(np.float32) * (1.0 / 255.0)
    assert np.allclose(out[40:80, 40:80], interior, atol=1e-6)


def test_exr_presets_registered_and_existing_presets_unchanged() -> None:
    for pid in ("exr_sequence", "exr_rgba_sequence"):
        assert pid in MATTE_PRESETS
        assert pid in VALID_MATTE_PRESETS
        assert MATTE_PRESETS[pid].is_sequence is True
        assert MATTE_PRESETS[pid].supports_timecode is False
    assert MATTE_PRESETS["exr_sequence"].label == "OpenEXR Sequence (32-bit Float Gray)"
    assert MATTE_PRESETS["exr_rgba_sequence"].label == "OpenEXR Sequence (32-bit Float Linear RGBA)"
    # Estimator baselines are grounded in 1080p ZIP16 FFmpeg probes scaled to 4K.
    assert MATTE_PRESETS["exr_sequence"].mb_per_min_4k == 350.0
    assert MATTE_PRESETS["exr_sequence"].ms_per_frame_4k == 180.0
    assert MATTE_PRESETS["exr_rgba_sequence"].mb_per_min_4k == 18000.0
    assert MATTE_PRESETS["exr_rgba_sequence"].ms_per_frame_4k == 420.0
    # Existing presets untouched.
    assert MATTE_PRESETS["png16_sequence"].mb_per_min_4k == 110.0
    assert MATTE_PRESETS["png16_sequence"].ms_per_frame_4k == 85.0
    assert MATTE_PRESETS["prores4444_alpha"].mb_per_min_4k == 2070.0
    assert MATTE_PRESETS["prores4444_alpha"].ms_per_frame_4k == 318.6
    assert MATTE_PRESETS["prores4444_alpha"].is_sequence is False
    assert MATTE_PRESETS["prores422hq_gray"].mb_per_min_4k == 650.0
    assert MATTE_PRESETS["prores422hq_gray"].ms_per_frame_4k == 212.7
    assert MATTE_PRESETS["prores422hq_gray"].is_sequence is False
    assert "prores422hq_gray" in VALID_MATTE_PRESETS


def _exr_cfg(preset: str, tmp_path: Path) -> ExportConfig:
    return ExportConfig(
        mode="matte",
        preset=preset,
        dest=tmp_path / "out",
        w=64,
        h=48,
        fps_num=24,
        fps_den=1,
        frame_count=4,
    )


def test_exr_ffmpeg_argv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("stridit.pipeline.exporter.find_executable", lambda name: "ffmpeg")
    for preset, pix_fmt in (("exr_sequence", "grayf32le"), ("exr_rgba_sequence", "gbrapf32le")):
        cfg = _exr_cfg(preset, tmp_path)
        cmd = build_ffmpeg_command(cfg, compute_partial_path(cfg.dest, is_sequence=True))
        assert cmd[cmd.index("-c:v") + 1] == "exr"
        assert cmd[cmd.index("-compression") + 1] == "zip16"
        # Raw input pix_fmt (first -pix_fmt after rawvideo) and output pix_fmt.
        pix_fmt_values = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-pix_fmt"]
        assert pix_fmt_values == [pix_fmt, pix_fmt]
        assert cmd[-1].replace("\\", "/").endswith("frame_%06d.exr")


def test_export_session_expected_frame_bytes_exr(tmp_path: Path) -> None:
    gray = ExportSession(_exr_cfg("exr_sequence", tmp_path))
    assert gray.expected_frame_bytes == 64 * 48 * 4
    rgba = ExportSession(_exr_cfg("exr_rgba_sequence", tmp_path))
    assert rgba.expected_frame_bytes == 64 * 48 * 16


def _ensure_offscreen_app() -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    if QApplication.instance() is None:
        QApplication([])


def _make_export_dialog(tmp_path: Path) -> Any:
    from stridit.app.export_dialog import ExportDialog

    src = tmp_path / "clip.mp4"
    src.write_bytes(b"src")
    info = {
        "path": str(src),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
        "avg_frame_rate": "24/1",
    }
    return ExportDialog(info, default_mode="matte", default_dir=tmp_path / "exports")


def _select_preset(dlg: Any, preset_id: str) -> None:
    idx = dlg.preset_combo.findData(preset_id)
    assert idx >= 0, f"preset {preset_id} not in combo"
    dlg.preset_combo.setCurrentIndex(idx)


def test_export_dialog_exr_rgba_defaults_premultiplied_and_toggles(tmp_path: Path) -> None:
    _ensure_offscreen_app()
    dlg = _make_export_dialog(tmp_path)

    _select_preset(dlg, "exr_rgba_sequence")
    assert dlg.alpha_mode_combo.currentData() == "premultiplied"
    assert dlg.alpha_mode_combo.isEnabled() is True
    assert dlg.defringe_check.isEnabled() is True

    straight_idx = dlg.alpha_mode_combo.findData("straight")
    dlg.alpha_mode_combo.setCurrentIndex(straight_idx)
    assert dlg.try_accept() is True
    assert dlg.request is not None
    assert dlg.request.alpha_mode == "straight"

    # Switching away does not force alpha; switching back re-defaults premultiplied.
    _select_preset(dlg, "prores4444_alpha")
    assert dlg.alpha_mode_combo.currentData() == "straight"
    _select_preset(dlg, "exr_rgba_sequence")
    assert dlg.alpha_mode_combo.currentData() == "premultiplied"
    dlg.close()


def test_export_dialog_exr_gray_disables_alpha_and_defringe(tmp_path: Path) -> None:
    _ensure_offscreen_app()
    dlg = _make_export_dialog(tmp_path)

    _select_preset(dlg, "exr_sequence")
    assert dlg.alpha_mode_combo.isEnabled() is False
    assert dlg.defringe_check.isEnabled() is False

    _select_preset(dlg, "png16_sequence")
    assert dlg.alpha_mode_combo.isEnabled() is True
    assert dlg.defringe_check.isEnabled() is True
    dlg.close()
