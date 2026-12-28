"""In-app Quick Start Guide dialog."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from stridit.app.ui.dialogs_base import DialogFooter, DialogHeader, StyledDialog
from stridit.app.ui.tokens import TEXT_PRIMARY, TEXT_SECONDARY
from stridit.core.identity import APP_NAME


class QuickStartDialog(StyledDialog):
    """Concise 4-step workflow guide and plain-English VFX glossary."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} — Quick Start Guide")
        self.setMinimumSize(560, 460)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        root.addWidget(
            DialogHeader(
                title="Quick Start Guide",
                subtitle="4 steps to create a clean cutout or soft-alpha matte.",
                icon_name="sparkles",
                parent=self,
            )
        )

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget(scroll)
        body = QVBoxLayout(content)
        body.setContentsMargins(0, 0, 6, 0)
        body.setSpacing(12)

        steps_html = (
            f"<h3 style='color:{TEXT_PRIMARY};margin:0 0 6px 0;'>Workflow</h3>"
            f"<ol style='color:{TEXT_SECONDARY};margin:0;padding-left:18px;line-height:1.45;'>"
            "<li><b>Open a Video (Ctrl+O)</b> — Drag and drop a clip onto the window. "
            "Source videos are always strictly read-only.</li>"
            "<li><b>Select Your Subject</b> — Left-click your subject with <b>Point (P)</b> "
            "(right-click to exclude background), or drag a box with <b>Box (R)</b>.</li>"
            "<li><b>Track Across Frames (T)</b> — Press <b>T</b> to track across the clip "
            "or active In/Out range. Fix any frame with <b>Brush (B)</b> / <b>Eraser (E)</b>, "
            "then press <b>Shift+R</b> to lock and re-track only that span.</li>"
            "<li><b>Refine &amp; Export (Ctrl+R / Ctrl+E)</b> — Click <b>Refine Matte</b> "
            "for soft hair edges, inspect against <b>Magenta</b> or <b>Checker</b> backdrop "
            "(hold <b>\\</b> to peek at Original), and export via <b>Ctrl+E</b>.</li>"
            "</ol>"
            f"<h3 style='color:{TEXT_PRIMARY};margin:14px 0 6px 0;'>Key Terms</h3>"
            f"<ul style='color:{TEXT_SECONDARY};margin:0;padding-left:18px;line-height:1.45;'>"
            "<li><b>Overlay / Alpha / Magenta:</b> Preview modes to check mask edges. "
            "Magenta highlights leftover green-screen or bright halos immediately.</li>"
            "<li><b>Feather:</b> Softens the matte boundary in pixels for natural blends.</li>"
            "<li><b>Choke:</b> Negative values shrink the edge inward to trim halos; "
            "positive values expand outward.</li>"
            "<li><b>Gamma:</b> Below 1.0 tightens faint edge wisps; above 1.0 boosts "
            "semi-transparent hair detail.</li>"
            "<li><b>De-fringe:</b> Cleans background color bleed from semi-transparent edges.</li>"
            "<li><b>Premultiplied vs. Straight Alpha:</b> Use <b>Premultiplied</b> for "
            "DaVinci Resolve / Fusion; use <b>Straight</b> for After Effects / Premiere.</li>"
            "</ul>"
            f"<p style='color:{TEXT_SECONDARY};margin:12px 0 0 0;'>"
            "Press <b>F1</b> anytime for the searchable Keyboard Shortcuts sheet.</p>"
        )
        lbl = QLabel(steps_html, content)
        lbl.setTextFormat(Qt.TextFormat.RichText)
        lbl.setWordWrap(True)
        lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        body.addWidget(lbl)
        body.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, stretch=1)

        footer = DialogFooter(confirm_text="Close", cancel_text=None, primary=True, parent=self)
        footer.confirmed.connect(self.accept)
        root.addWidget(footer)
