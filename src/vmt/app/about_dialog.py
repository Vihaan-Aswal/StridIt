"""About and third-party licenses dialog (M6A-03, FR-Y03, T-I04, docs/07 §6, docs/11 §9)."""

from __future__ import annotations

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from vmt.core.identity import APP_NAME, APP_VERSION, NON_COMMERCIAL_NOTICE
from vmt.core.licenses import (
    COMPONENTS,
    build_third_party_licenses_text,
    resolve_bundled_notices_file,
)


class AboutDialog(QDialog):
    """Displays app version, non-commercial notice, and full third-party licenses."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"About {APP_NAME} & Licenses")
        self.resize(760, 560)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        title = QLabel(f"{APP_NAME} v{APP_VERSION}", self)
        title.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(title)

        notice = QLabel(NON_COMMERCIAL_NOTICE, self)
        notice.setStyleSheet("font-weight: bold; color: #f0b860;")
        layout.addWidget(notice)

        summary = QLabel(
            "Offline single-subject AI video masking tool "
            f"({len(COMPONENTS)} third-party components).",
            self,
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        self.licenses_view = QPlainTextEdit(self)
        self.licenses_view.setReadOnly(True)
        self.licenses_view.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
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
