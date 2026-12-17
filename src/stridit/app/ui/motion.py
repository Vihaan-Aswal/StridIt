"""Watchdog-safe micro-animation helpers with automatic offscreen instant snap (NFR-P3, T-U01).

Never uses QGraphicsOpacityEffect. All animations are parent-owned and snap immediately
when QT_QPA_PLATFORM == "offscreen", PYTEST_CURRENT_TEST is set, or Windows client-area
animations are disabled.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QEasingCurve, QObject, QPropertyAnimation, QVariantAnimation

_SPI_GETCLIENTAREAANIMATION = 0x1042


def _windows_animations_enabled() -> bool:
    if sys.platform != "win32":
        return True
    try:
        enabled = ctypes.c_int(1)
        ok = ctypes.windll.user32.SystemParametersInfoW(
            _SPI_GETCLIENTAREAANIMATION,
            0,
            ctypes.byref(enabled),
            0,
        )
        return bool(enabled.value) if ok else True
    except Exception:
        return True


def animations_enabled() -> bool:
    """Return True only when interactive desktop animations are allowed."""
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        return False
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return _windows_animations_enabled()


def animate_variant(
    parent: QObject,
    start: Any,
    end: Any,
    duration_ms: int,
    on_value: Callable[[Any], None],
    *,
    on_finished: Callable[[], None] | None = None,
    easing: QEasingCurve.Type = QEasingCurve.Type.OutCubic,
) -> QVariantAnimation | None:
    """Animate a value with ``OutCubic`` easing, or snap instantly when disabled."""
    if duration_ms <= 0 or not animations_enabled():
        on_value(end)
        if on_finished is not None:
            on_finished()
        return None
    anim = QVariantAnimation(parent)
    anim.setStartValue(start)
    anim.setEndValue(end)
    anim.setDuration(duration_ms)
    anim.setEasingCurve(easing)
    anim.valueChanged.connect(on_value)
    if on_finished is not None:
        anim.finished.connect(on_finished)
    anim.start(QVariantAnimation.DeletionPolicy.DeleteWhenStopped)
    return anim


def animate_property(
    target: QObject,
    prop_name: bytes,
    start: Any,
    end: Any,
    duration_ms: int,
    *,
    on_finished: Callable[[], None] | None = None,
    easing: QEasingCurve.Type = QEasingCurve.Type.OutCubic,
) -> QPropertyAnimation | None:
    """Animate a Qt property (e.g. ``b'windowOpacity'``), or snap instantly when disabled."""
    if duration_ms <= 0 or not animations_enabled():
        target.setProperty(prop_name.decode("ascii"), end)
        if on_finished is not None:
            on_finished()
        return None
    anim = QPropertyAnimation(target, prop_name, target)
    anim.setStartValue(start)
    anim.setEndValue(end)
    anim.setDuration(duration_ms)
    anim.setEasingCurve(easing)
    if on_finished is not None:
        anim.finished.connect(on_finished)
    anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)
    return anim
