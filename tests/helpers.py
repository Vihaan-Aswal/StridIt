"""Shared test polling and synchronization helpers (v0.2-A)."""

from __future__ import annotations

import time
from collections.abc import Callable


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 2.0,
    interval: float = 0.01,
    process_events: Callable[[], None] | None = None,
) -> bool:
    """Poll ``predicate`` until it returns True or ``timeout`` expires."""
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if process_events is not None:
            process_events()
        if predicate():
            return True
        time.sleep(interval)
    if process_events is not None:
        process_events()
    return bool(predicate())
