"""Generate THIRD_PARTY_LICENSES.txt for StridIt packaging."""

from __future__ import annotations

import argparse
from pathlib import Path

from stridit.core.atomic import atomic_write_text
from stridit.core.identity import THIRD_PARTY_LICENSES_FILENAME
from stridit.core.licenses import build_third_party_licenses_text

DEFAULT_OUTPUT = Path(r".stridit_dev\build") / THIRD_PARTY_LICENSES_FILENAME


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate THIRD_PARTY_LICENSES.txt")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output file path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)
    text = build_third_party_licenses_text()
    atomic_write_text(args.output, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
