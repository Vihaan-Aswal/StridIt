"""About and third-party licenses dialog (M6A-03, FR-Y03, T-I04, docs/07 §6, docs/11 §9)."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import DialogFooter, StyledDialog
from stridit.app.ui.icons import build_app_icon
from stridit.app.ui.primitives import SectionDivider, StatusPill, make_mono_font
from stridit.app.ui.tokens import TEXT_PRIMARY, TEXT_SECONDARY
from stridit.core.identity import APP_NAME, APP_VERSION, NON_COMMERCIAL_NOTICE
from stridit.core.licenses import (
    COMPONENTS,
    build_third_party_licenses_text,
    resolve_bundled_notices_file,
)


class AboutDialog(StyledDialog):
    """Displays branded hero header, non-commercial notice, and third-party licenses."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, title=f"About {APP_NAME} & Licenses")
        self.resize(760, 560)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        # Branded hero header (all product/version strings routed via core/identity.py)
        hero = QHBoxLayout()
        hero.setSpacing(14)
        icon_lbl = QLabel(self)
        icon_lbl.setPixmap(build_app_icon().pixmap(48, 48))
        hero.addWidget(icon_lbl)

        hero_col = QVBoxLayout()
        hero_col.setContentsMargins(0, 0, 0, 0)
        hero_col.setSpacing(4)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)
        title = QLabel(APP_NAME, self)
        title.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 18px; font-weight: 600;")
        title_row.addWidget(title)
        title_row.addWidget(StatusPill(f"v{APP_VERSION}", variant="accent", parent=self))
        title_row.addStretch(1)
        hero_col.addLayout(title_row)

        tagline = QLabel(
            "Offline multi-subject AI video rotoscoping & alpha matting studio.",
            self,
        )
        tagline.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        tagline.setWordWrap(True)
        hero_col.addWidget(tagline)
        hero.addLayout(hero_col, stretch=1)
        layout.addLayout(hero)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        for text, variant in (
            ("MIT", "neutral"),
            ("Apache-2.0", "neutral"),
            ("S-Lab 1.0 Non-Commercial", "warning"),
            ("External FFmpeg · GPL-3.0", "neutral"),
        ):
            badge_row.addWidget(StatusPill(text, variant=variant, parent=self))
        badge_row.addStretch(1)
        layout.addLayout(badge_row)

        notice = QLabel(NON_COMMERCIAL_NOTICE, self)
        notice.setProperty("callout", "warning")
        notice.setWordWrap(True)
        layout.addWidget(notice)

        layout.addWidget(
            SectionDivider(
                f"Third-Party Licenses ({len(COMPONENTS)} components)",
                top_hairline=True,
                parent=self,
            )
        )

        self.licenses_view = QPlainTextEdit(self)
        self.licenses_view.setReadOnly(True)
        self.licenses_view.setFont(make_mono_font(9))
        self.licenses_view.setPlainText(self._load_notices_text())
        layout.addWidget(self.licenses_view, stretch=1)

        self.footer = DialogFooter(
            confirm_text="Close",
            cancel_text=None,
            primary=False,
            parent=self,
        )
        self.footer.confirmed.connect(self.accept)
        layout.addWidget(self.footer)
        self.setTabOrder(self.licenses_view, self.footer.confirm_btn)

    @staticmethod
    def _load_notices_text() -> str:
        bundled = resolve_bundled_notices_file()
        if bundled is not None:
            return bundled.read_text(encoding="utf-8", errors="replace")
        return build_third_party_licenses_text()
