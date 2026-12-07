"""Byte-budgeted LRU frame-cache memory governor (M1-06, NFR-M2, FR-M02)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

K = TypeVar("K", bound=Hashable)


@dataclass(frozen=True)
class CacheStats:
    """Snapshot of ``FrameCache`` memory usage and hit/eviction counters."""

    used_bytes: int
    max_bytes: int
    item_count: int
    hits: int
    misses: int
    evictions: int


def compute_proxy_cache_budget_bytes(
    ram_budget_gb: float,
    *,
    fraction: float = 0.05,
    min_bytes: int = 128 * 1024 * 1024,
    max_bytes: int = 512 * 1024 * 1024,
) -> int:
    """Derive a bounded proxy RAM cache cap from ``AppConfig.ram_budget_gb`` (NFR-M2)."""
    if ram_budget_gb <= 0.0:
        raise ValueError(f"ram_budget_gb must be positive, got {ram_budget_gb}")
    raw = int(ram_budget_gb * (1024**3) * fraction)
    return max(min_bytes, min(max_bytes, raw))


class FrameCache(Generic[K]):
    """Thread-safe, byte-budgeted LRU cache for decoded video frames (M1-06, NFR-M2).

    Evicts least-recently-used entries before inserting so ``used_bytes`` never
    exceeds ``max_bytes``. Single frames larger than ``max_bytes`` are rejected.
    """

    def __init__(self, max_bytes: int) -> None:
        if max_bytes <= 0:
            raise ValueError(f"max_bytes must be positive, got {max_bytes}")
        self._max_bytes = max_bytes
        self._used_bytes = 0
        self._entries: OrderedDict[K, NDArray[np.uint8]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._lock = threading.RLock()

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._entries

    def get(self, key: K) -> NDArray[np.uint8] | None:
        """Return cached frame for ``key`` and mark it most-recently-used, or ``None``."""
        with self._lock:
            frame = self._entries.get(key)
            if frame is None:
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return frame

    def put(self, key: K, frame: NDArray[np.uint8]) -> bool:
        """Insert or replace ``key`` with ``frame`` while enforcing ``max_bytes``.

        Returns ``True`` if stored, or ``False`` if ``frame.nbytes > max_bytes``.
        """
        frame_bytes = int(frame.nbytes)
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._used_bytes -= int(existing.nbytes)

            if frame_bytes > self._max_bytes:
                return False

            while self._entries and (self._used_bytes + frame_bytes) > self._max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._used_bytes -= int(evicted.nbytes)
                self._evictions += 1

            self._entries[key] = frame
            self._used_bytes += frame_bytes
            return True

    def evict(self, key: K) -> bool:
        """Remove ``key`` if present and reclaim its bytes."""
        with self._lock:
            removed = self._entries.pop(key, None)
            if removed is None:
                return False
            self._used_bytes -= int(removed.nbytes)
            return True

    def clear(self) -> None:
        """Drop all cached frames and reset ``used_bytes`` to zero."""
        with self._lock:
            self._entries.clear()
            self._used_bytes = 0

    def stats(self) -> CacheStats:
        """Return an atomic snapshot of cache memory and hit/miss/eviction metrics."""
        with self._lock:
            return CacheStats(
                used_bytes=self._used_bytes,
                max_bytes=self._max_bytes,
                item_count=len(self._entries),
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
            )
