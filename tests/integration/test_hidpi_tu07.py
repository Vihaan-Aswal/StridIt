"""High-DPI layout verification across 100%, 125%, 150%, 200% (M1-12, FR-Y09, T-U07)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_PROBE_SCRIPT = """
import os
import sys
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from stridit.app.main_window import MainWindow, apply_dark_palette

QApplication.setHighDpiScaleFactorRoundingPolicy(
    Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
)
app = QApplication([])
apply_dark_palette(app)
win = MainWindow(show_error_dialogs=False)
win.show()
win.resize(1280, 760)
app.processEvents()

for name, w in (
    ("tools_panel", win.tools_panel),
    ("viewer_panel", win.viewer_panel),
    ("inspector_panel", win.inspector_panel),
    ("timeline_bar", win.timeline_bar),
    ("gpu_label", win.gpu_label),
    ("jobs_label", win.jobs_label),
    ("disk_label", win.disk_label),
    ("play_btn", win.timeline_bar.play_btn),
    ("slider", win.timeline_bar.slider),
    ("readout_label", win.timeline_bar.readout_label),
):
    assert w.isVisible(), f"{name} not visible"
    assert w.width() > 0 and w.height() > 0, f"{name} zero geometry: {w.size()}"

assert win.viewer_panel.width() >= 300, f"viewer too narrow: {win.viewer_panel.width()}"
assert win.viewer_panel.height() >= 200, f"viewer too short: {win.viewer_panel.height()}"
assert win.timeline_bar.slider.width() >= 50, "timeline slider too narrow"

r_tools = win.tools_panel.geometry()
r_viewer = win.viewer_panel.geometry()
r_insp = win.inspector_panel.geometry()
assert r_tools.right() < r_viewer.left(), f"tools overlaps viewer: {r_tools} vs {r_viewer}"
assert r_viewer.right() < r_insp.left(), f"viewer overlaps inspector: {r_viewer} vs {r_insp}"

from PySide6.QtGui import QFont, QFontMetrics
from stridit.app.ui.tokens import FONT_UI_FAMILIES

active_font = QFont()
active_font.setFamilies(list(FONT_UI_FAMILIES))
active_font.setPixelSize(11)
active_font.setWeight(QFont.Weight.DemiBold)
fm = QFontMetrics(active_font)

src_btn = win.top_canvas_bar.qc_segmented.button("source")
assert src_btn is not None and src_btn.text() == "Original", "Expected full 'Original' label"
for seg in (win.top_canvas_bar.qc_segmented, win.inspector_panel.inspector_tabs):
    for key, btn in seg.buttons().items():
        text_w = max(fm.horizontalAdvance(btn.text()), fm.boundingRect(btn.text()).width())
        w_before = btn.width()
        assert w_before >= text_w + 12, f"{btn.text()!r} clipped: {w_before} < {text_w + 12}"
        seg.set_current(key, emit=False)
        app.processEvents()
        assert btn.width() == w_before, f"{btn.text()!r} width jittered: {w_before}->{btn.width()}"

win.close()
app.processEvents()
"""


@pytest.mark.parametrize("scale_factor", ["1.0", "1.25", "1.5", "2.0"])
def test_tu07_hidpi_layout_no_clipping_or_overlap(tmp_path: Path, scale_factor: str) -> None:
    """T-U07: Primary panels and controls render cleanly at 100%, 125%, 150%, and 200%."""
    data_dir = tmp_path / f"vmt_{scale_factor}"
    data_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["QT_SCALE_FACTOR"] = scale_factor
    env["STRIDIT_DATA_DIR"] = str(data_dir)

    res = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert res.returncode == 0, (
        f"QT_SCALE_FACTOR={scale_factor} failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    )
