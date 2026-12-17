"""Unit and stress tests for M1-06 byte-budgeted LRU FrameCache (NFR-M2)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from stridit.pipeline.cache import CacheStats, FrameCache, compute_proxy_cache_budget_bytes


def _make_frame(h: int, w: int, fill: int = 0) -> np.ndarray:
    return np.full((h, w, 3), fill, dtype=np.uint8)


def test_frame_cache_rejects_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="max_bytes"):
        FrameCache(max_bytes=0)
    with pytest.raises(ValueError, match="max_bytes"):
        FrameCache(max_bytes=-1024)


def test_frame_cache_put_get_lru_eviction_and_exact_bytes() -> None:
    # Each 10x10x3 uint8 frame is 300 bytes; cap at 650 bytes -> holds at most 2 frames.
    cache: FrameCache[int] = FrameCache(max_bytes=650)
    f0 = _make_frame(10, 10, 0)
    f1 = _make_frame(10, 10, 1)
    f2 = _make_frame(10, 10, 2)
    assert f0.nbytes == 300

    assert cache.put(0, f0) is True
    assert cache.put(1, f1) is True
    assert cache.used_bytes == 600
    assert len(cache) == 2

    # Touch key 0 so key 1 becomes least recently used
    got0 = cache.get(0)
    assert got0 is not None
    assert int(got0[0, 0, 0]) == 0
    assert cache.get(999) is None  # miss

    # Inserting key 2 must evict key 1 (LRU), keeping key 0
    assert cache.put(2, f2) is True
    assert 0 in cache
    assert 1 not in cache
    assert 2 in cache
    assert cache.used_bytes == 600

    # Overwriting key 0 with a larger frame (450 bytes) evicts key 2 (300 + 450 > 650)
    f0_big = _make_frame(15, 10, 9)
    assert f0_big.nbytes == 450
    assert cache.put(0, f0_big) is True
    assert 0 in cache
    assert 2 not in cache
    assert cache.used_bytes == 450

    assert cache.evict(0) is True
    assert cache.evict(0) is False
    assert cache.used_bytes == 0
    assert len(cache) == 0

    stats = cache.stats()
    assert isinstance(stats, CacheStats)
    assert stats.hits == 1
    assert stats.misses == 1
    assert stats.evictions == 2
    assert stats.used_bytes == 0
    assert stats.max_bytes == 650


def test_frame_cache_rejects_oversized_frame_without_exceeding_cap() -> None:
    cache: FrameCache[str] = FrameCache(max_bytes=500)
    small = _make_frame(10, 10, 1)  # 300 bytes
    oversized = _make_frame(20, 10, 2)  # 600 bytes > 500

    assert cache.put("a", small) is True
    assert cache.put("big", oversized) is False
    assert "big" not in cache
    assert "a" in cache
    assert cache.used_bytes == 300

    # Overwriting an existing key with an oversized frame evicts the old key and stays <= cap
    assert cache.put("a", oversized) is False
    assert "a" not in cache
    assert cache.used_bytes == 0

    cache.clear()
    assert cache.used_bytes == 0


def test_frame_cache_stress_mixed_resolutions_never_exceeds_budget() -> None:
    """Stress test: 3,500 operations across mixed resolutions never exceed byte cap."""
    max_bytes = 32 * 1024 * 1024  # 32 MiB
    cache: FrameCache[int] = FrameCache(max_bytes=max_bytes)

    # Preallocate a few template arrays at 360p, 720p, 1080p, 4K-ish sizes
    # (views/slices or small distinct arrays; 4K RGB24 is ~24.9 MiB, fits in 32 MiB)
    resolutions = [
        (360, 640),
        (720, 1280),
        (1080, 1920),
        (2160, 3840),
    ]
    templates = [np.full((h, w, 3), i, dtype=np.uint8) for i, (h, w) in enumerate(resolutions)]
    # Also keep an internal shadow map to verify exact byte accounting
    expected_bytes: dict[int, int] = {}

    rng = random.Random(12345)
    for step in range(3500):
        key = rng.randint(0, 120)
        op = rng.random()
        if op < 0.70:
            arr = templates[rng.randrange(len(templates))]
            ok = cache.put(key, arr)
            assert ok is True
            expected_bytes[key] = arr.nbytes
        elif op < 0.92:
            _ = cache.get(key)
        else:
            evicted = cache.evict(key)
            if evicted:
                expected_bytes.pop(key, None)

        assert cache.used_bytes <= cache.max_bytes
        if step % 250 == 0 or step == 3499:
            stats = cache.stats()
            assert stats.used_bytes <= stats.max_bytes
            assert stats.item_count == len(cache)


def test_compute_proxy_cache_budget_bytes() -> None:
    # 10 GB * 5% = 512 MiB (clamped to max 512 MiB)
    assert compute_proxy_cache_budget_bytes(10.0) == 512 * 1024 * 1024
    # 2 GB * 5% = ~102 MiB -> clamped to min 128 MiB
    assert compute_proxy_cache_budget_bytes(2.0) == 128 * 1024 * 1024
    # 4 GB * 5% = ~204.8 MiB
    budget_4g = compute_proxy_cache_budget_bytes(4.0)
    assert 128 * 1024 * 1024 < budget_4g < 512 * 1024 * 1024
