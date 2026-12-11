"""GUI entry point: ``python -m vmt.app`` (M0-11, FR-Y09)."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from vmt.app.main_window import MainWindow, apply_dark_palette, load_app_icon
from vmt.core.config import load_config
from vmt.core.identity import APP_NAME
from vmt.core.logging_setup import configure_logging, shutdown_logging


def main(argv: list[str] | None = None) -> int:
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(APP_NAME)
    icon = load_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)
    apply_dark_palette(app)

    cfg = load_config()
    configure_logging(cfg)
    try:
        window = MainWindow(config=cfg)
        window.show()
        return app.exec()
    finally:
        shutdown_logging()


if __name__ == "__main__":
    raise SystemExit(main())
