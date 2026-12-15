"""Public re-exports for StridIt v1.1 design system and UI primitives (FR-Y09)."""

from __future__ import annotations

from vmt.app.ui.dialogs_base import (
    StyledDialog,
    show_confirm,
    show_crash,
    show_error,
    show_warning,
)
from vmt.app.ui.empty_state import EmptyStateOverlay
from vmt.app.ui.icons import ICON_NAMES, make_icon, render_icon_pixmap
from vmt.app.ui.motion import animate_property, animate_variant, animations_enabled
from vmt.app.ui.primitives import (
    Divider,
    IconToolButton,
    JumpSlider,
    SectionHeader,
    StatusPill,
    WheelGuardFilter,
    install_wheel_guard,
    make_mono_font,
)
from vmt.app.ui.shortcuts import (
    SHORTCUT_SPECS,
    ShortcutSpec,
    guard_single_key,
    is_text_input_focused,
)
from vmt.app.ui.theme import (
    apply_theme,
    apply_windows_dark_titlebar,
    build_global_stylesheet,
)
from vmt.app.ui.toasts import ToastManager, ToastSeverity, ToastWidget

__all__ = [
    "ICON_NAMES",
    "SHORTCUT_SPECS",
    "Divider",
    "EmptyStateOverlay",
    "IconToolButton",
    "JumpSlider",
    "SectionHeader",
    "ShortcutSpec",
    "StatusPill",
    "StyledDialog",
    "ToastManager",
    "ToastSeverity",
    "ToastWidget",
    "WheelGuardFilter",
    "animate_property",
    "animate_variant",
    "animations_enabled",
    "apply_theme",
    "apply_windows_dark_titlebar",
    "build_global_stylesheet",
    "guard_single_key",
    "install_wheel_guard",
    "is_text_input_focused",
    "make_icon",
    "make_mono_font",
    "render_icon_pixmap",
    "show_confirm",
    "show_crash",
    "show_error",
    "show_warning",
]
