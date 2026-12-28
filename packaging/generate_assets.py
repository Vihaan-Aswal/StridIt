"""Generate Windows .ico and PyInstaller VSVersionInfo from identity.py (M6B-02, P-17)."""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from stridit.app.ui.icons import APP_ICON_SIZES, APP_ICON_SVG  # noqa: E402
from stridit.core.identity import (  # noqa: E402
    APP_NAME,
    APP_VERSION,
    NON_COMMERCIAL_NOTICE,
    UI_EXECUTABLE_NAME,
)


def _render_svg_qimage(size_px: int) -> object:
    """Render the production SVG logo at ``size_px`` x ``size_px`` as an RGBA QImage."""
    from PySide6.QtCore import QByteArray, QRectF, Qt
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    if QGuiApplication.instance() is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QGuiApplication([])

    renderer = QSvgRenderer(QByteArray(APP_ICON_SVG.encode("utf-8")))
    if not renderer.isValid():
        raise RuntimeError("Failed to parse APP_ICON_SVG")

    img = QImage(size_px, size_px, QImage.Format.Format_RGBA8888)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        renderer.render(painter, QRectF(0.0, 0.0, float(size_px), float(size_px)))
    finally:
        painter.end()
    return img


def _render_svg_png(size_px: int) -> bytes:
    """Render the production SVG logo at ``size_px`` x ``size_px`` as RGBA PNG bytes."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImage, QImageWriter

    img = _render_svg_qimage(size_px)
    assert isinstance(img, QImage)
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        writer = QImageWriter(buf, QByteArray(b"PNG"))
        if not writer.write(img):
            raise RuntimeError(f"Failed to encode {size_px}x{size_px} PNG icon")
        return bytes(buf.data().data())
    finally:
        buf.close()


def _encode_ico_dib(img_obj: object) -> bytes:
    """Encode a QImage as a 32-bit bottom-up BMP DIB frame with 1-bpp AND mask for .ico."""
    from PySide6.QtGui import QImage

    assert isinstance(img_obj, QImage)
    argb = img_obj.convertToFormat(QImage.Format.Format_ARGB32)
    px = argb.width()
    h = argb.height()
    bpl = argb.bytesPerLine()
    raw = bytes(argb.constBits())
    rows = bytearray(px * h * 4)
    row_bytes = px * 4
    for y in range(h):
        src_off = (h - 1 - y) * bpl
        dst_off = y * row_bytes
        rows[dst_off : dst_off + row_bytes] = raw[src_off : src_off + row_bytes]
    and_stride = ((px + 31) // 32) * 4
    and_mask = bytes(and_stride * h)
    header = struct.pack(
        "<IiiHHIIiiII",
        40,  # biSize (BITMAPINFOHEADER)
        px,  # biWidth
        h * 2,  # biHeight (XOR + AND)
        1,  # biPlanes
        32,  # biBitCount
        0,  # biCompression (BI_RGB)
        len(rows),  # biSizeImage
        0,
        0,
        0,
        0,
    )
    return header + bytes(rows) + and_mask


def write_ico(path: Path) -> None:
    """Write a hybrid Windows .ico (DIB for <256 px for instant shell load, PNG for 256 px)."""
    frames: list[tuple[int, bytes]] = []
    for px in APP_ICON_SIZES:
        if px >= 256:
            frames.append((px, _render_svg_png(px)))
        else:
            frames.append((px, _encode_ico_dib(_render_svg_qimage(px))))
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries = bytearray()
    payload = bytearray()
    for px, data in frames:
        dim = 0 if px >= 256 else px
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + bytes(entries) + bytes(payload))


def _resolve_wizard_font_families() -> tuple[str, str]:
    """Load Windows TrueType UI fonts explicitly so offscreen Qt never draws tofu boxes."""
    from PySide6.QtGui import QFontDatabase

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    regular_family = "Segoe UI"
    semibold_family = "Segoe UI"

    def _try_load(candidates: tuple[str, ...]) -> str | None:
        for fname in candidates:
            fp = win_fonts / fname
            if not fp.is_file():
                continue
            font_id = QFontDatabase.addApplicationFont(str(fp))
            if font_id >= 0:
                families = QFontDatabase.applicationFontFamilies(font_id)
                if families:
                    return str(families[0])
        return None

    loaded_regular = _try_load(("segoeui.ttf", "arial.ttf", "calibri.ttf"))
    if loaded_regular:
        regular_family = loaded_regular
    loaded_semi = _try_load(("seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"))
    if loaded_semi:
        semibold_family = loaded_semi
    else:
        semibold_family = regular_family
    return semibold_family, regular_family


def write_wizard_images(out_dir: Path) -> tuple[Path, Path]:
    """Generate branded dark Swiss Cutout 'S' 24-bit BMP artwork for Inno Setup 7."""
    from PySide6.QtCore import QByteArray, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    if win_fonts.is_dir() and "QT_QPA_FONTDIR" not in os.environ:
        os.environ["QT_QPA_FONTDIR"] = str(win_fonts)

    if QGuiApplication.instance() is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QGuiApplication([])

    title_family, body_family = _resolve_wizard_font_families()

    renderer = QSvgRenderer(QByteArray(APP_ICON_SVG.encode("utf-8")))
    if not renderer.isValid():
        raise RuntimeError("Failed to parse APP_ICON_SVG")

    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sidebar image (328x628 = 200% HiDPI for Inno Setup's 164x314 sidebar)
    sb_w, sb_h = 328, 628
    sb = QImage(sb_w, sb_h, QImage.Format.Format_RGB888)
    sb.fill(QColor("#181818"))
    p = QPainter(sb)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        # Subtle blue top/left studio accent + right hairline divider
        p.fillRect(QRectF(0.0, 0.0, float(sb_w), 4.0), QColor("#3B82F6"))
        p.fillRect(QRectF(0.0, 0.0, 3.0, float(sb_h)), QColor("#3B82F6"))
        p.fillRect(QRectF(float(sb_w - 1), 0.0, 1.0, float(sb_h)), QColor("#2A2A2A"))

        # Centered Swiss Cutout 'S' mark
        logo_size = 112.0
        logo_x = (sb_w - logo_size) * 0.5
        logo_y = 190.0
        renderer.render(p, QRectF(logo_x, logo_y, logo_size, logo_size))

        # Wordmark
        title_font = QFont(title_family, 26, QFont.Weight.DemiBold)
        p.setFont(title_font)
        p.setPen(QColor("#F4F4F5"))
        p.drawText(
            QRectF(16.0, 322.0, float(sb_w - 32), 46.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            APP_NAME,
        )

        # Subtitle
        sub_font = QFont(body_family, 11, QFont.Weight.Normal)
        p.setFont(sub_font)
        p.setPen(QColor("#A3A3A3"))
        p.drawText(
            QRectF(16.0, 370.0, float(sb_w - 32), 28.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "Offline AI Video Masking",
        )

        # Version caption near bottom
        ver_font = QFont(body_family, 10, QFont.Weight.Normal)
        p.setFont(ver_font)
        p.setPen(QColor("#737373"))
        p.drawText(
            QRectF(16.0, float(sb_h - 46), float(sb_w - 32), 24.0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            f"v{APP_VERSION}",
        )
    finally:
        p.end()

    sidebar_path = out_dir / "wizard_sidebar.bmp"
    if not sb.save(str(sidebar_path), "BMP"):
        raise RuntimeError(f"Failed to save {sidebar_path}")

    # 2. Small header image (110x110 = 200% HiDPI for Inno Setup's 55x55 corner icon)
    sm_sz = 110
    sm = QImage(sm_sz, sm_sz, QImage.Format.Format_RGB888)
    sm.fill(QColor("#181818"))
    ps = QPainter(sm)
    try:
        ps.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        icon_dim = 84.0
        pad = (sm_sz - icon_dim) * 0.5
        renderer.render(ps, QRectF(pad, pad, icon_dim, icon_dim))
    finally:
        ps.end()

    small_path = out_dir / "wizard_small.bmp"
    if not sm.save(str(small_path), "BMP"):
        raise RuntimeError(f"Failed to save {small_path}")

    return sidebar_path, small_path


def _version_tuple(ver: str) -> tuple[int, int, int, int]:
    parts = [int(p) for p in ver.split(".") if p.isdigit()]
    while len(parts) < 4:
        parts.append(0)
    return (parts[0], parts[1], parts[2], parts[3])


def write_version_info(path: Path) -> None:
    """Write a PyInstaller Windows VSVersionInfo text file sourced from identity.py."""
    vt = _version_tuple(APP_VERSION)
    content = f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={vt},
    prodvers={vt},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '040904B0',
          [
            StringStruct('CompanyName', '{APP_NAME} ({NON_COMMERCIAL_NOTICE})'),
            StringStruct('FileDescription', '{APP_NAME} — Offline AI Video Masking'),
            StringStruct('FileVersion', '{APP_VERSION}'),
            StringStruct('InternalName', '{APP_NAME}'),
            StringStruct('LegalCopyright', '{NON_COMMERCIAL_NOTICE}'),
            StringStruct('OriginalFilename', '{UI_EXECUTABLE_NAME}'),
            StringStruct('ProductName', '{APP_NAME}'),
            StringStruct('ProductVersion', '{APP_VERSION}')
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate StridIt icon and PE version info")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r".stridit_dev\build"),
    )
    args = parser.parse_args(argv)
    write_ico(args.out_dir / "stridit.ico")
    write_wizard_images(args.out_dir)
    write_version_info(args.out_dir / "version_info.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
