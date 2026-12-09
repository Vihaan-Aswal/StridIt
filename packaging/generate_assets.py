"""Generate Windows .ico and PyInstaller VSVersionInfo from identity.py (M6B-02, P-17)."""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

from vmt.core.identity import (
    APP_NAME,
    APP_VERSION,
    NON_COMMERCIAL_NOTICE,
    UI_EXECUTABLE_NAME,
)


def _make_png_32x32() -> bytes:
    """Create a minimal 32x32 RGBA PNG icon (dark slate tile with teal mask ring)."""
    w, h = 32, 32
    rows = bytearray()
    for y in range(h):
        rows.append(0)  # filter type 0
        for x in range(w):
            dx = x - 15.5
            dy = y - 15.5
            dist2 = dx * dx + dy * dy
            if dist2 <= 9.5 * 9.5 and dist2 >= 5.5 * 5.5:
                r, g, b, a = 64, 210, 185, 255
            elif dist2 < 5.5 * 5.5:
                r, g, b, a = 240, 245, 250, 255
            else:
                r, g, b, a = 28, 32, 40, 255
            rows.extend((r, g, b, a))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), level=9)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def write_ico(path: Path) -> None:
    """Write a PNG-encoded 32x32 Windows .ico file."""
    png = _make_png_32x32()
    # ICONDIR (6 bytes) + ICONDIRENTRY (16 bytes) + PNG payload
    header = struct.pack("<HHH", 0, 1, 1)
    entry = struct.pack("<BBBBHHII", 32, 32, 0, 0, 1, 32, len(png), 6 + 16)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + entry + png)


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
