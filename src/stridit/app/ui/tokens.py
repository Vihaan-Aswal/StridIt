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

SEMANTIC_SUCCESS = "#3DA668"
SEMANTIC_SUCCESS_BG = "#1A251E"
SEMANTIC_SUCCESS_BORDER = "#2A4032"
SEMANTIC_WARNING = "#C9923A"
SEMANTIC_WARNING_BG = "#262017"
SEMANTIC_WARNING_BORDER = "#423622"
SEMANTIC_DANGER = "#C95252"
SEMANTIC_DANGER_BG = "#281A1A"
SEMANTIC_DANGER_BORDER = "#4A2929"
SEMANTIC_INFO = ACCENT_PRIMARY
SEMANTIC_INFO_BG = "#1A2330"
SEMANTIC_INFO_BORDER = "#2B3D54"
SEMANTIC_LOCKED = "#D4AE4A"

TEXT_SUCCESS = "#A7D7B9"
TEXT_WARNING = "#DFC391"
TEXT_DANGER = "#E5A3A3"
TEXT_INFO = "#B6CEEC"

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
