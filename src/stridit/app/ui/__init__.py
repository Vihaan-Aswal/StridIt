"""Public re-exports for the v1.1 design system and UI primitives (FR-Y09)."""

from __future__ import annotations

from stridit.app.ui.dialogs_base import (
    DialogFooter,
    DialogHeader,
    StyledDialog,
    show_confirm,
    show_crash,
    show_error,
    show_warning,
)
from stridit.app.ui.empty_state import EmptyStateOverlay
from stridit.app.ui.icons import ICON_NAMES, build_app_icon, make_icon, render_icon_pixmap
from stridit.app.ui.motion import animate_property, animate_variant, animations_enabled
from stridit.app.ui.primitives import (
    Divider,
    IconToolButton,
    JumpSlider,
    KeycapBadge,
    KeycapSequence,
    SectionDivider,
    SectionHeader,
    SegmentedControl,
    StatusPill,
    WheelGuardFilter,
    install_wheel_guard,
    make_mono_font,
)
from stridit.app.ui.shortcuts import (
    SHORTCUT_SPECS,
    ShortcutSpec,
    guard_single_key,
    is_text_input_focused,
)
from stridit.app.ui.theme import (
    apply_theme,
    apply_windows_dark_titlebar,
    build_global_stylesheet,
)
from stridit.app.ui.toasts import ToastManager, ToastSeverity, ToastWidget

__all__ = [
    "ICON_NAMES",
    "SHORTCUT_SPECS",
    "DialogFooter",
    "DialogHeader",
    "Divider",
    "EmptyStateOverlay",
    "IconToolButton",
    "JumpSlider",
    "KeycapBadge",
    "KeycapSequence",
    "SectionDivider",
    "SectionHeader",
    "SegmentedControl",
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
    "build_app_icon",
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
