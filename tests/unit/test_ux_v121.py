"""Unit tests for v1.2.1 UX polish: Quick Start, Help actions, tooltips, and collapsed errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from stridit.core.errors import InternalError, format_error_for_user
from stridit.core.identity import DATA_DIR_ENV_VAR


def test_internal_error_hides_raw_detail_from_user() -> None:
    err = InternalError("Traceback: secret internal detail 12345")
    msg = format_error_for_user(err)
    assert "secret internal detail" not in msg
    assert "Copy Diagnostics" in msg


def test_quick_start_dialog_and_help_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(tmp_path / "stridit_data"))

    from PySide6.QtWidgets import QApplication, QPlainTextEdit, QPushButton

    from stridit.app.main_window import MainWindow
    from stridit.app.quick_start_dialog import QuickStartDialog
    from stridit.app.ui.dialogs_base import _MessageDialog

    QApplication.instance() or QApplication([])

    qs = QuickStartDialog()
    try:
        assert "Quick Start Guide" in qs.windowTitle()
    finally:
        qs.close()

    # Crash/error dialog details start collapsed behind Technical Details toggle
    md = _MessageDialog(
        None,
        title="Oops",
        message="Something went wrong.",
        icon_name="alert-triangle",
        icon_color="#E0B15A",
        details="Traceback line 1\nTraceback line 2",
    )
    try:
        boxes = md.findChildren(QPlainTextEdit)
        assert len(boxes) == 1
        assert boxes[0].isHidden()
        toggles = [b for b in md.findChildren(QPushButton) if "Technical Details" in b.text()]
        assert len(toggles) == 1
        toggles[0].setChecked(True)
        assert not boxes[0].isHidden()
    finally:
        md.close()

    win = MainWindow(show_error_dialogs=False, check_models_on_startup=False)
    try:
        assert hasattr(win, "quick_start_action")
        assert hasattr(win, "open_logs_action")
        assert hasattr(win, "open_data_action")
        assert win.shortcuts_action.shortcut().toString() == "F1"
        assert not win.undo_action.isEnabled()
        assert not win.redo_action.isEnabled()
        assert "Open a video" in win.statusBar().currentMessage()
        assert "Open a video" in win.export_btn.toolTip()
    finally:
        win.close()
