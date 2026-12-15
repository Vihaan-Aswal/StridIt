"""Design tokens for the v1.1 studio dark theme (FR-Y09, NFR-P3, D-01).

Strictly neutral achromatic surfaces (R == G == B) for color-accurate VFX matte review,
Windows 11/10 typography stacks, 4 px spacing grid, radii, and animation durations.
"""

from __future__ import annotations

# -- Neutral Achromatic Surface Ramp (R == G == B) ---------------------------
BG_CANVAS = "#121212"
BG_APP = "#181818"
BG_SURFACE = "#1E1E1E"
BG_ELEVATED = "#262626"
BG_HOVER = "#2F2F2F"
BG_ACTIVE = "#383838"

# -- Border Ramp -------------------------------------------------------------
BORDER_SUBTLE = "#2A2A2A"
BORDER_DEFAULT = "#3A3A3A"
BORDER_STRONG = "#525252"

# -- Text Ramp ---------------------------------------------------------------
TEXT_PRIMARY = "#EBEBEB"
TEXT_SECONDARY = "#A3A3A3"
TEXT_MUTED = "#737373"

# -- Accent & Semantic Colors ------------------------------------------------
ACCENT_PRIMARY = "#3B82F6"
ACCENT_HOVER = "#60A5FA"
ACCENT_SUBTLE = "#1E3A5F"

SEMANTIC_SUCCESS = "#22C55E"
SEMANTIC_SUCCESS_BG = "#14301E"
SEMANTIC_WARNING = "#F59E0B"
SEMANTIC_WARNING_BG = "#332610"
SEMANTIC_DANGER = "#EF4444"
SEMANTIC_DANGER_BG = "#3A1818"
SEMANTIC_INFO = ACCENT_PRIMARY
SEMANTIC_INFO_BG = ACCENT_SUBTLE
SEMANTIC_LOCKED = "#FACC15"

TEXT_SUCCESS = "#86EFAC"
TEXT_WARNING = "#FDE68A"
TEXT_DANGER = "#FCA5A5"
TEXT_INFO = "#BFDBFE"

# -- Typography --------------------------------------------------------------
FONT_UI = '"Segoe UI Variable Text", "Segoe UI", sans-serif'
FONT_UI_FAMILIES: tuple[str, ...] = ("Segoe UI Variable Text", "Segoe UI")
FONT_MONO = '"Cascadia Mono", "Consolas", monospace'
FONT_MONO_FAMILIES: tuple[str, ...] = ("Cascadia Mono", "Consolas")

FONT_SIZE_SECTION = 11
FONT_SIZE_CAPTION = 11
FONT_SIZE_BODY = 12
FONT_SIZE_TITLE = 15

# -- 4 px Spacing & Radius Grid ----------------------------------------------
SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_5 = 20
SPACE_6 = 24

RADIUS_SM = 4
RADIUS_MD = 6
RADIUS_LG = 8

# -- Animation Durations (ms) ------------------------------------------------
ANIM_FAST_MS = 110
ANIM_NORMAL_MS = 150
ANIM_SLOW_MS = 180
