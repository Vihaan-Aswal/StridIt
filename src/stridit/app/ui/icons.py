"""Embedded 24x24 stroke-based SVG icon registry with HiDPI LRU caching (FR-Y09, NFR-P3)."""

from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

from stridit.app.ui.tokens import TEXT_MUTED, TEXT_PRIMARY

_SVG_TEMPLATE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
    'fill="none" stroke="{color}" stroke-width="1.75" '
    'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
)

# Crisp 24x24 Lucide-style stroke paths (no external files to package).
_ICON_PATHS: dict[str, str] = {
    "point": ('<circle cx="12" cy="12" r="3"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4"/>'),
    "box": (
        '<rect x="4" y="4" width="16" height="16" rx="2" stroke-dasharray="3 2"/>'
        '<path d="M9 12h6M12 9v6"/>'
    ),
    "brush": (
        '<path d="m18.5 3.5 2 2-9.5 9.5-3.5 1 1-3.5Z"/>'
        '<path d="M7.5 16.5c-1.5 0-3 1-3.5 3 2.2 0 4.2-.8 5-2.5"/>'
    ),
    "eraser": (
        '<path d="m7 21-4.3-4.3c-1-1-1-2.5 0-3.4l9.6-9.6c1-1 2.5-1 3.4 0l5.6 5.6'
        'c1 1 1 2.5 0 3.4L13 21Z"/>'
        '<path d="M22 21H7"/>'
        '<path d="m5 11 9 9"/>'
    ),
    "pan": (
        '<path d="M18 11V6a2 2 0 0 0-4 0v4"/>'
        '<path d="M14 10V4a2 2 0 0 0-4 0v6"/>'
        '<path d="M10 10.5V6a2 2 0 0 0-4 0v8"/>'
        '<path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2a8 8 0 0 1-7.4-5l-1.9-4.5'
        'a2 2 0 0 1 3.3-2.1L6 13"/>'
    ),
    "play": '<polygon points="6 4 20 12 6 20 6 4" fill="{color}"/>',
    "pause": (
        '<rect x="6" y="4" width="4" height="16" rx="1" fill="{color}"/>'
        '<rect x="14" y="4" width="4" height="16" rx="1" fill="{color}"/>'
    ),
    "step-back": ('<path d="M6 5v14"/><polygon points="19 6 9 12 19 18 19 6" fill="{color}"/>'),
    "step-forward": ('<path d="M18 5v14"/><polygon points="5 6 15 12 5 18 5 6" fill="{color}"/>'),
    "track-back": '<path d="m15 18-6-6 6-6"/>',
    "track": ('<path d="M4 12h16"/><path d="m8 8-4 4 4 4"/><path d="m16 8 4 4-4 4"/>'),
    "track-forward": '<path d="m9 18 6-6-6-6"/>',
    "sparkles": (
        '<path d="m12 3 1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9Z"/>'
        '<path d="M19 15v4M17 17h4"/>'
    ),
    "eye": (
        '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "eye-off": (
        '<path d="M9.9 4.2A10.7 10.7 0 0 1 12 4c6.5 0 10 8 10 8a17.8 17.8 0 0 1-3.1 4.2"/>'
        '<path d="M6.6 6.6A17.7 17.7 0 0 0 2 12s3.5 8 10 8a10.7 10.7 0 0 0 5.4-1.5"/>'
        '<path d="m2 2 20 20"/>'
    ),
    "lock": (
        '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>'
    ),
    "unlock": (
        '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 7.4-2"/>'
    ),
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "pencil": ('<path d="M17 3a2.8 2.8 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>'),
    "trash": (
        '<path d="M3 6h18"/>'
        '<path d="M8 6V4h8v2"/>'
        '<path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/>'
    ),
    "volume-2": (
        '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/>'
        '<path d="M15.5 8.5a5 5 0 0 1 0 7"/>'
        '<path d="M19 5a9 9 0 0 1 0 14"/>'
    ),
    "volume-x": (
        '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="m22 9-6 6M16 9l6 6"/>'
    ),
    "volume-off": ('<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M16 12h4"/>'),
    "zoom-in": ('<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3M11 8v6M8 11h6"/>'),
    "zoom-out": ('<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3M8 11h6"/>'),
    "maximize": (
        '<path d="M8 3H5a2 2 0 0 0-2 2v3M21 8V5a2 2 0 0 0-2-2h-3'
        'M3 16v3a2 2 0 0 0 2 2h3M16 21h3a2 2 0 0 0 2-2v-3"/>'
    ),
    "flag": (
        '<path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/>'
        '<line x1="4" y1="22" x2="4" y2="15"/>'
    ),
    "flag-prev": (
        '<path d="m8 8-4 4 4 4"/>'
        '<path d="M11 14s1-1 3-1 3 1.5 6 1.5V5.5c-3 0-4-1.5-6-1.5s-3 1-3 1z"/>'
        '<line x1="11" y1="20" x2="11" y2="14"/>'
    ),
    "flag-next": (
        '<path d="m16 8 4 4-4 4"/>'
        '<path d="M4 14s1-1 3-1 3 1.5 6 1.5V5.5c-3 0-4-1.5-6-1.5s-3 1-3 1z"/>'
        '<line x1="4" y1="20" x2="4" y2="14"/>'
    ),
    "key": ('<polygon points="12 3 21 12 12 21 3 12 12 3"/>'),
    "key-prev": ('<path d="m8 8-4 4 4 4"/><polygon points="15 6 21 12 15 18 9 12 15 6"/>'),
    "key-next": ('<path d="m16 8 4 4-4 4"/><polygon points="9 6 15 12 9 18 3 12 9 6"/>'),
    "undo": ('<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>'),
    "x": '<path d="M18 6 6 18M6 6l12 12"/>',
    "alert-triangle": (
        '<path d="M10.3 3.8 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.8'
        'a2 2 0 0 0-3.4 0Z"/>'
        '<path d="M12 9v4M12 17h.01"/>'
    ),
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "folder": (
        '<path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9l-2-2H4'
        'a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2Z"/>'
    ),
    "film": (
        '<rect x="2" y="4" width="20" height="16" rx="2"/>'
        '<path d="M7 4v16M17 4v16M2 12h20M2 8h5M2 16h5M17 8h5M17 16h5"/>'
    ),
    "sliders": (
        '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3"/>'
        '<path d="M2 14h4M10 8h4M18 16h4"/>'
    ),
    "chevron-right": '<path d="m9 18 6-6-6-6"/>',
    "chevron-down": '<path d="m6 9 6 6 6-6"/>',
    "chevron-up": '<path d="m18 15-6-6-6 6"/>',
    "rotate-ccw": ('<path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>'),
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2" fill="{color}"/>',
    "export": (
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/>'
        '<line x1="12" y1="3" x2="12" y2="15"/>'
    ),
    "opacity": ('<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 0 1 0 16Z" fill="{color}"/>'),
    "details": ('<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>'),
    "external-link": (
        '<path d="M15 3h6v6"/>'
        '<path d="M10 14 21 3"/>'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
    ),
}

ICON_NAMES: frozenset[str] = frozenset(_ICON_PATHS.keys())


def _default_dpr() -> float:
    app = QApplication.instance()
    if isinstance(app, QApplication):
        screen = app.primaryScreen()
        if screen is not None:
            return max(1.0, float(screen.devicePixelRatio()))
    return 1.0


@lru_cache(maxsize=256)
def render_icon_pixmap(
    name: str,
    size_px: int = 16,
    color_hex: str = TEXT_PRIMARY,
    dpr: float = 1.0,
) -> QPixmap:
    """Render an embedded SVG icon into a HiDPI ``QPixmap`` with LRU caching."""
    body_template = _ICON_PATHS.get(name)
    if body_template is None:
        raise KeyError(f"Unknown icon name: {name!r}")
    safe_dpr = max(1.0, round(float(dpr), 2))
    px_size = max(1, round(size_px * safe_dpr))
    body = body_template.format(color=color_hex)
    svg_bytes = _SVG_TEMPLATE.format(color=color_hex, body=body).encode("utf-8")

    pixmap = QPixmap(px_size, px_size)
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg_bytes))
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        renderer.render(painter, QRectF(0.0, 0.0, float(px_size), float(px_size)))
    finally:
        painter.end()
    pixmap.setDevicePixelRatio(safe_dpr)
    return pixmap


def make_icon(
    name: str,
    size_px: int = 16,
    color_hex: str = TEXT_PRIMARY,
    *,
    disabled_color_hex: str = TEXT_MUTED,
    dpr: float | None = None,
) -> QIcon:
    """Build a ``QIcon`` with crisp Normal and Disabled HiDPI pixmaps."""
    eff_dpr = _default_dpr() if dpr is None else max(1.0, float(dpr))
    icon = QIcon()
    icon.addPixmap(
        render_icon_pixmap(name, size_px, color_hex, eff_dpr),
        QIcon.Mode.Normal,
        QIcon.State.Off,
    )
    icon.addPixmap(
        render_icon_pixmap(name, size_px, disabled_color_hex, eff_dpr),
        QIcon.Mode.Disabled,
        QIcon.State.Off,
    )
    return icon


APP_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" '
    'fill="none">\n'
    '  <rect x="2" y="2" width="60" height="60" rx="14" fill="#181818" stroke="#2E2E2E" '
    'stroke-width="1.5"/>\n'
    '  <path d="M 24 13 H 49 L 41 21 H 27 L 22.5 25.5 L 34 37 H 23 L 15 29 V 22 Z" '
    'fill="#F4F4F5"/>\n'
    '  <path d="M 40 51 H 15 L 23 43 H 37 L 41.5 38.5 L 30 27 H 41 L 49 35 V 42 Z" '
    'fill="#3B82F6"/>\n'
    "</svg>"
)
_APP_ICON_SVG = APP_ICON_SVG
APP_ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)


def build_app_icon() -> QIcon:
    """Render a crisp multi-resolution vector application icon (16..256 px)."""
    icon = QIcon()
    renderer = QSvgRenderer(QByteArray(APP_ICON_SVG.encode("utf-8")))
    for px in APP_ICON_SIZES:
        pm = QPixmap(px, px)
        pm.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pm)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            renderer.render(painter, QRectF(0.0, 0.0, float(px), float(px)))
        finally:
            painter.end()
        icon.addPixmap(pm)
    return icon
