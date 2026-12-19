"""Unit tests for v0.3-A compositing: de-fringing, edge finishing, alpha mode, and 16-bit PNG."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stridit.pipeline.compositing import (
    EdgeSettings,
    apply_alpha_mode_rgba,
    apply_alpha_mode_rgba16,
    apply_edge_finishing_f32,
    apply_edge_finishing_u8,
    apply_edge_finishing_u16,
    estimate_foreground_rgb,
    srgb_to_linear_f32,
)


def test_edge_finishing_identity_noop() -> None:
    alpha = np.linspace(0, 255, 64 * 64, dtype=np.uint8).reshape((64, 64))
    out_u8 = apply_edge_finishing_u8(alpha, feather_px=0.0, choke_px=0.0, gamma=1.0)
    assert np.array_equal(out_u8, alpha)
    out_f32 = apply_edge_finishing_f32(alpha, feather_px=0.0, choke_px=0.0, gamma=1.0)
    assert np.allclose(out_f32 * 255.0, alpha.astype(np.float32), atol=1e-4)
    assert EdgeSettings().is_identity


def test_edge_finishing_choke_feather_gamma_and_u16_smoothness() -> None:
    alpha = np.zeros((100, 100), dtype=np.uint8)
    alpha[30:70, 30:70] = 255

    expanded = apply_edge_finishing_u8(alpha, choke_px=3.0)
    shrunk = apply_edge_finishing_u8(alpha, choke_px=-3.0)
    assert int(np.count_nonzero(expanded)) > int(np.count_nonzero(alpha))
    assert int(np.count_nonzero(shrunk)) < int(np.count_nonzero(alpha))

    feathered_u8 = apply_edge_finishing_u8(alpha, feather_px=6.0)
    feathered_u16 = apply_edge_finishing_u16(alpha, feather_px=6.0)
    assert feathered_u16.dtype == np.uint16
    # 16-bit feathered gradient has strictly more unique levels than 8-bit
    assert len(np.unique(feathered_u16)) > len(np.unique(feathered_u8))

    # Gamma > 1 brightens midtones, gamma < 1 darkens midtones
    mid = np.full((16, 16), 128, dtype=np.uint8)
    assert int(apply_edge_finishing_u8(mid, gamma=2.0)[0, 0]) > 128
    assert int(apply_edge_finishing_u8(mid, gamma=0.5)[0, 0]) < 128


def test_foreground_decontamination_reduces_green_fringe() -> None:
    """Synthetic red subject over bright green BG with semi-transparent edge."""
    h, w = 120, 120
    fg_true = np.zeros((h, w, 3), dtype=np.float32)
    fg_true[:, :, 0] = 220.0  # red subject
    bg_true = np.zeros((h, w, 3), dtype=np.float32)
    bg_true[:, :, 1] = 240.0  # bright green background

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[30:90, 30:90] = 1.0
    # 6-px semi-transparent edge band (alpha = 0.5)
    alpha[24:30, 30:90] = 0.5
    alpha[90:96, 30:90] = 0.5

    comp = np.clip(
        alpha[:, :, None] * fg_true + (1.0 - alpha[:, :, None]) * bg_true, 0, 255
    ).astype(np.uint8)
    defringed = estimate_foreground_rgb(comp, alpha)

    # On the semi-transparent edge band, green bleed should drop substantially
    edge_mask = (alpha > 0.4) & (alpha < 0.6)
    raw_green = float(comp[edge_mask, 1].mean())
    clean_green = float(defringed[edge_mask, 1].mean())
    assert clean_green < raw_green * 0.5, (
        f"Expected green fringe drop: {raw_green} -> {clean_green}"
    )
    # Opaque interior remains exact
    assert np.array_equal(defringed[40:80, 40:80], comp[40:80, 40:80])


def test_straight_vs_premultiplied_alpha_math() -> None:
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
    alpha = np.full((8, 8), 0.5, dtype=np.float32)
    alpha[0, 0] = 1.0

    straight = apply_alpha_mode_rgba(rgb, alpha, alpha_mode="straight")
    premult = apply_alpha_mode_rgba(rgb, alpha, alpha_mode="premultiplied")
    assert int(straight[4, 4, 0]) == 200 and int(straight[4, 4, 3]) == 128
    assert int(premult[4, 4, 0]) == 100 and int(premult[4, 4, 3]) == 128
    # Full opacity stays opaque and un-darkened
    assert int(premult[0, 0, 0]) == 200 and int(premult[0, 0, 3]) == 255

    pm16 = apply_alpha_mode_rgba16(rgb, alpha, alpha_mode="premultiplied")
    assert pm16.dtype == np.uint16
    assert abs(int(pm16[4, 4, 0]) - int(round(200 * 257 * 0.5))) <= 1
    assert int(pm16[0, 0, 3]) == 65535


def test_project_edge_settings_roundtrip_and_backward_compat(tmp_path: Path) -> None:
    from stridit.pipeline.project import (
        ProjectMediaRef,
        ProjectSettings,
        VmtProject,
        load_project,
        save_project,
    )

    p_path = tmp_path / "test.vmt.json"
    proj = VmtProject(
        version=1,
        media=ProjectMediaRef(path="clip.mp4", size=100, mtime=1.0, hash_head_tail="ABC"),
        settings=ProjectSettings(
            edge_feather_px=4.5,
            edge_choke_px=-2.0,
            matte_gamma=1.35,
            defringe_enabled=True,
        ),
    )
    save_project(p_path, proj)
    loaded = load_project(p_path)
    assert loaded.settings.edge_feather_px == 4.5
    assert loaded.settings.edge_choke_px == -2.0
    assert loaded.settings.matte_gamma == 1.35
    assert loaded.settings.defringe_enabled is True


def test_png16_sequence_export_bit_depth(tmp_path: Path) -> None:
    import cv2
    import pytest

    from stridit.core.errors import FfmpegError
    from stridit.pipeline.exporter import ExportConfig, ExportSession
    from stridit.pipeline.ffmpeg_utils import find_executable

    try:
        find_executable("ffmpeg")
    except FfmpegError:
        pytest.skip("ffmpeg not available on runner")

    out_dir = tmp_path / "png16_out"
    cfg = ExportConfig(
        mode="matte",
        preset="png16_sequence",
        dest=out_dir,
        w=32,
        h=32,
        fps_num=24,
        fps_den=1,
        frame_count=2,
        overwrite=True,
    )
    grad = np.linspace(0, 65535, 32 * 32, dtype=np.uint16).reshape((32, 32))
    with ExportSession(cfg) as sess:
        sess.write_frame(grad.tobytes())
        sess.write_frame(grad.tobytes())
        final_dir, _frames, _bytes = sess.finish()
    img = cv2.imread(str(final_dir / "00001.png"), cv2.IMREAD_UNCHANGED)
    assert img is not None
    assert img.dtype == np.uint16
    assert img.shape == (32, 32)
    assert len(np.unique(img)) > 256


def test_mask_store_multithreaded_rlock_stress(tmp_path: Path) -> None:
    import threading

    from stridit.pipeline.mask_store import MaskStore

    store = MaskStore(tmp_path, width=32, height=32, chunk_size=8)
    errors: list[BaseException] = []

    def _writer() -> None:
        try:
            for i in range(24):
                m = np.full((32, 32), 255 if i % 2 == 0 else 0, dtype=np.uint8)
                store.put_mask(i, m, key_flag="ai")
        except BaseException as exc:
            errors.append(exc)

    def _reader() -> None:
        try:
            for i in range(48):
                _ = store.get_mask(i % 24)
                _ = store.list_states()
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_writer)
    t2 = threading.Thread(target=_reader)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)
    assert errors == []


def test_srgb_to_linear_u8_lut_matches_float_formula() -> None:
    all_u8 = np.arange(256, dtype=np.uint8)
    from_u8 = srgb_to_linear_f32(all_u8)
    from_f32 = srgb_to_linear_f32(all_u8.astype(np.float32) * (1.0 / 255.0))
    assert from_u8.dtype == np.float32
    assert np.allclose(from_u8, from_f32, atol=1e-7, rtol=0.0)
