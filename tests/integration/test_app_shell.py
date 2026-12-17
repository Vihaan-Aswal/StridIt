"""Integration tests for M0-11 PySide6 MainWindow lifecycle & settings persistence."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.core.config import load_config
from stridit.core.identity import APP_TITLE


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_main_window_opens_sweeps_orphans_and_persists_settings(stridit_data_dir: Path) -> None:
    app = _ensure_offscreen_app()

    # Create an unlocked orphan session before launch to verify startup sweep (FR-S02)
    orphan_dir = stridit_data_dir / "sessions" / "orphan_on_boot"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    (orphan_dir / "dummy.txt").write_text("stale", encoding="utf-8")

    # First launch: opens cleanly, sweeps orphan, updates a setting, closes cleanly
    win1 = MainWindow()
    assert win1.windowTitle() == APP_TITLE
    assert not orphan_dir.exists()
    assert win1.gpu_label.text().startswith("GPU:")

    updated = replace(win1.config, proxy_max_h=540, refine_edges=True)
    win1.update_config(updated)
    win1.close()
    app.processEvents()

    # Second launch: settings survive restart
    reloaded = load_config()
    assert reloaded.proxy_max_h == 540
    assert reloaded.refine_edges is True

    win2 = MainWindow()
    assert win2.config.proxy_max_h == 540
    assert win2.config.refine_edges is True
    win2.close()
    app.processEvents()
