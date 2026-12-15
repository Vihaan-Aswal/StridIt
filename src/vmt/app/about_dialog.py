"""About and third-party licenses dialog (M6A-03, FR-Y03, T-I04, docs/07 §6, docs/11 §9)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog
from vmt.app.ui.primitives import StatusPill, make_mono_font
from vmt.core.identity import APP_NAME, APP_VERSION, NON_COMMERCIAL_NOTICE
from vmt.core.licenses import (
    COMPONENTS,
    build_third_party_licenses_text,
    resolve_bundled_notices_file,
)


class AboutDialog(StyledDialog):
    """Displays app version, multi-subject summary, non-commercial notice, and licenses."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, title=f"About {APP_NAME} & Licenses")
        self.resize(760, 560)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        title = QLabel(f"{APP_NAME} v{APP_VERSION}", self)
        title.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(title)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        for text, variant in (
            ("MIT", "neutral"),
            ("Apache-2.0", "neutral"),
            ("S-Lab 1.0 Non-Commercial", "warning"),
            ("FFmpeg GPL-3.0 (external)", "neutral"),
        ):
            badge_row.addWidget(StatusPill(text, variant=variant, parent=self))
        badge_row.addStretch(1)
        layout.addLayout(badge_row)

        notice = QLabel(NON_COMMERCIAL_NOTICE, self)
        notice.setProperty("callout", "warning")
        notice.setWordWrap(True)
        layout.addWidget(notice)

        summary = QLabel(
            "Offline multi-subject AI video rotoscoping & alpha matting studio "
            f"({len(COMPONENTS)} third-party components).",
            self,
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        self.licenses_view = QPlainTextEdit(self)
        self.licenses_view.setReadOnly(True)
        self.licenses_view.setFont(make_mono_font(9))
        self.licenses_view.setPlainText(self._load_notices_text())
        layout.addWidget(self.licenses_view, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.accept)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    @staticmethod
    def _load_notices_text() -> str:
        bundled = resolve_bundled_notices_file()
        if bundled is not None:
            return bundled.read_text(encoding="utf-8", errors="replace")
        return build_third_party_licenses_text()
