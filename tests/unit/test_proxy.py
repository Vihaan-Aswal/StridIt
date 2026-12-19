"""Unit tests for M1-05 ProxyService (P-01, FR-M02, NFR-P3, NFR-D1)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from stridit.pipeline.decoder import FrameDecoder
from stridit.pipeline.proxy import ProxyService, compute_proxy_dimensions, resize_to_proxy


def test_compute_proxy_dimensions_even_and_capped() -> None:
    assert compute_proxy_dimensions(1920, 1080, max_h=720) == (1280, 720)
    assert compute_proxy_dimensions(3840, 2160, max_h=720) == (1280, 720)
    assert compute_proxy_dimensions(641, 361, max_h=720) == (640, 360)
    assert compute_proxy_dimensions(720, 1280, max_h=720) == (404, 720)
    assert compute_proxy_dimensions(320, 180, max_h=720) == (320, 180)


def test_resize_to_proxy_uses_inter_area_and_returns_contiguous_uint8() -> None:
    src = np.full((1080, 1920, 3), 128, dtype=np.uint8)
    out = resize_to_proxy(src, 1280, 720)
    assert out.shape == (720, 1280, 3)
    assert out.dtype == np.uint8
    assert out.flags["C_CONTIGUOUS"]


def test_proxy_service_mjpeg_file_and_cleanup(
    tmp_path: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    clip = synthetic_clip_factory(
        name="src_1080.mp4", width=1280, height=720, fps=24, duration_sec=0.5
    )
    proxy_dir = tmp_path / "session" / "proxy"
    cache_cap = 8 * 1024 * 1024  # 8 MiB

    with (
        FrameDecoder(clip) as dec,
        ProxyService(
            dec,
            proxy_dir=proxy_dir,
            max_h=480,
            max_cache_bytes=cache_cap,
        ) as proxy,
    ):
        assert proxy.proxy_dims == (854, 480)
        assert proxy.using_proxy_file is True
        assert proxy.proxy_file_path is not None
        assert proxy.proxy_file_path.exists()

        f0 = proxy.get_frame(0)
        assert f0.shape == (480, 854, 3)
        assert f0.dtype == np.uint8
        assert proxy.cache.used_bytes <= cache_cap

        # Cache hit on second access
        f0_again = proxy.get_frame(0)
        assert np.array_equal(f0, f0_again)
        assert proxy.cache.stats().hits >= 1

        # Custom max_h request
        f_small = proxy.get_frame(1, max_h=360)
        assert f_small.shape == (360, 640, 3)

        saved_path = proxy.proxy_file_path

    # Closing ProxyService deletes the short-lived proxy file
    assert not saved_path.exists()


def test_proxy_service_ram_fallback_when_no_dir_or_disk_cap_exceeded(
    tmp_path: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    clip = synthetic_clip_factory(name="src.mp4", width=640, height=360, fps=24, duration_sec=0.5)
    with FrameDecoder(clip) as dec:
        # 1. No proxy_dir -> RAM fallback
        with ProxyService(dec, proxy_dir=None, max_h=720, max_cache_bytes=4 * 1024 * 1024) as p1:
            assert p1.using_proxy_file is False
            f = p1.get_frame(0)
            assert f.shape == (360, 640, 3)

        # 2. Projected size exceeds disk cap -> RAM fallback without writing file
        proxy_dir = tmp_path / "proxy_capped"
        with ProxyService(
            dec,
            proxy_dir=proxy_dir,
            max_h=720,
            max_cache_bytes=4 * 1024 * 1024,
            max_proxy_disk_bytes=1,
        ) as p2:
            assert p2.using_proxy_file is False
            assert not (proxy_dir / "proxy.mov").exists()
            f2 = p2.get_frame(2)
            assert f2.shape == (360, 640, 3)
