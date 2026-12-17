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

from vmt.app.ui.icons import APP_ICON_SIZES, APP_ICON_SVG  # noqa: E402
from vmt.core.identity import (  # noqa: E402
    APP_NAME,
    APP_VERSION,
    NON_COMMERCIAL_NOTICE,
    UI_EXECUTABLE_NAME,
)


def _render_svg_png(size_px: int) -> bytes:
    """Render the production SVG logo at ``size_px`` x ``size_px`` as RGBA PNG bytes."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
    from PySide6.QtGui import QGuiApplication, QImage, QImageWriter, QPainter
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

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        writer = QImageWriter(buf, QByteArray(b"PNG"))
        if not writer.write(img):
            raise RuntimeError(f"Failed to encode {size_px}x{size_px} PNG icon")
        return bytes(buf.data().data())
    finally:
        buf.close()


def write_ico(path: Path) -> None:
    """Write a multi-resolution PNG-encoded Windows .ico file from APP_ICON_SVG."""
    frames: list[tuple[int, bytes]] = [(px, _render_svg_png(px)) for px in APP_ICON_SIZES]
    header = struct.pack("<HHH", 0, 1, len(frames))
    offset = 6 + 16 * len(frames)
    entries = bytearray()
    payload = bytearray()
    for px, png in frames:
        dim = 0 if px >= 256 else px
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset))
        payload.extend(png)
        offset += len(png)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + bytes(entries) + bytes(payload))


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
            StringStruct('FileDescription', '{APP_NAME} Offline AI Video Masking Tool'),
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
    parser = argparse.ArgumentParser(description="Generate VMT icon and PE version info")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"D:\Video Masking Project Downloads\build"),
    )
    args = parser.parse_args(argv)
    write_ico(args.out_dir / "vmt.ico")
    write_version_info(args.out_dir / "version_info.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
