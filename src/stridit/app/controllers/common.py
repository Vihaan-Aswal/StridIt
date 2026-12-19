"""Shared helpers for MainWindow domain controllers (active layer lookup, cancellable futures)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import TYPE_CHECKING, TypeVar

from stridit.core.errors import CancelledError
from stridit.core.ipc_schemas import parse_obj_id
from stridit.pipeline.project import SubjectLayer, default_subject_layer

if TYPE_CHECKING:
    from stridit.app.main_window import MainWindow

_T = TypeVar("_T")


def active_obj_id(win: MainWindow) -> int:
    """Return the validated active subject layer ``obj_id`` on ``win``."""
    return parse_obj_id(getattr(win, "_active_obj_id", 1))


def win_layers(win: MainWindow) -> tuple[SubjectLayer, ...]:
    """Return the non-empty tuple of subject layers on ``win``."""
    layers = getattr(win, "_subject_layers", None)
    if isinstance(layers, (list, tuple)) and layers:
        return tuple(layers)
    return (default_subject_layer(1),)


def await_cancellable_future(
    fut: Future[_T],
    *,
    timeout_s: float,
    cancel_event: threading.Event | None = None,
    on_cancel: Callable[[], None] | None = None,
    cancel_message: str = "Operation cancelled",
    timeout_message: str = "Operation timed out",
) -> _T:
    """Wait for ``fut`` while polling ``cancel_event`` every 50 ms."""
    if cancel_event is None:
        return fut.result(timeout=timeout_s)
    deadline = time.monotonic() + timeout_s
    while True:
        if cancel_event.is_set():
            if on_cancel is not None:
                on_cancel()
            raise CancelledError(cancel_message)
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            if on_cancel is not None:
                on_cancel()
            raise FutureTimeoutError(timeout_message)
        try:
            return fut.result(timeout=min(0.05, remaining))
        except FutureTimeoutError:
            continue
