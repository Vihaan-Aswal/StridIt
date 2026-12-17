"""Studio Empty-State card overlay for ViewerWidget when no clip is loaded (FR-Y09)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.icons import build_app_icon
from stridit.app.ui.tokens import (
    BG_CANVAS,
    BG_ELEVATED,
    BORDER_DEFAULT,
    RADIUS_LG,
    RADIUS_MD,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from stridit.core.identity import APP_NAME, PROJECT_FILE_EXTENSION


class EmptyStateOverlay(QWidget):
    """Centered elevated card with Open Video, Open Project, and clickable Recent Files."""

    open_video_clicked = Signal()
    open_project_clicked = Signal()
    recent_file_clicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.card = QFrame(self)
        self.card.setObjectName("emptyStateCard")
        self.card.setMinimumWidth(300)
        self.card.setMaximumWidth(420)
        self.card.setStyleSheet(
            f"QFrame#emptyStateCard {{ background-color: {BG_ELEVATED}; "
            f"border: 1px solid {BORDER_DEFAULT}; border-radius: {RADIUS_LG}px; }}"
        )
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(24, 22, 24, 20)
        card_layout.setSpacing(12)

        drop_zone = QFrame(self.card)
        drop_zone.setObjectName("emptyDropZone")
        drop_zone.setStyleSheet(
            f"QFrame#emptyDropZone {{ background-color: {BG_CANVAS}; "
            f"border: 1px dashed {BORDER_DEFAULT}; border-radius: {RADIUS_MD}px; }}"
        )
        dz_layout = QVBoxLayout(drop_zone)
        dz_layout.setContentsMargins(16, 18, 16, 16)
        dz_layout.setSpacing(8)

        icon_lbl = QLabel(drop_zone)
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setPixmap(build_app_icon().pixmap(40, 40))
        icon_lbl.setStyleSheet("border: none; background: transparent;")
        dz_layout.addWidget(icon_lbl)

        title = QLabel("Drop a video or project here", drop_zone)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setStyleSheet(
            f"border: none; background: transparent; color: {TEXT_PRIMARY}; "
            "font-size: 15px; font-weight: 600;"
        )
        dz_layout.addWidget(title)

        formats = QLabel(
            f"MP4 · MOV · MKV · AVI · *{PROJECT_FILE_EXTENSION}",
            drop_zone,
        )
        formats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        formats.setStyleSheet(
            f"border: none; background: transparent; color: {TEXT_MUTED}; font-size: 11px;"
        )
        dz_layout.addWidget(formats)
        card_layout.addWidget(drop_zone)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.open_video_btn = QPushButton("Open Video…", self.card)
        self.open_video_btn.setProperty("variant", "primary")
        self.open_video_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.open_video_btn.clicked.connect(self.open_video_clicked.emit)
        btn_row.addWidget(self.open_video_btn, stretch=1)

        self.open_project_btn = QPushButton("Open Project…", self.card)
        self.open_project_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.open_project_btn.clicked.connect(self.open_project_clicked.emit)
        btn_row.addWidget(self.open_project_btn, stretch=1)
        card_layout.addLayout(btn_row)

        self._recent_heading = QLabel("RECENT", self.card)
        self._recent_heading.setStyleSheet(
            f"border: none; background: transparent; color: {TEXT_MUTED}; "
            "font-size: 10px; font-weight: 600; margin-top: 4px;"
        )
        self._recent_heading.setVisible(False)
        card_layout.addWidget(self._recent_heading)

        self._recent_container = QWidget(self.card)
        self._recent_container.setStyleSheet("border: none; background: transparent;")
        self._recent_layout = QVBoxLayout(self._recent_container)
        self._recent_layout.setContentsMargins(0, 0, 0, 0)
        self._recent_layout.setSpacing(4)
        self._recent_container.setVisible(False)
        card_layout.addWidget(self._recent_container)

        footer = QLabel(f"{APP_NAME} — Offline AI Video Masking", self.card)
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setStyleSheet(
            f"border: none; background: transparent; color: {TEXT_MUTED}; font-size: 10px;"
        )
        card_layout.addWidget(footer)

        outer.addWidget(self.card)

    def set_recent_files(self, paths: list[str] | tuple[str, ...]) -> None:
        while self._recent_layout.count():
            item = self._recent_layout.takeAt(0)
            if item is not None:
                w = item.widget()
                if w is not None:
                    w.deleteLater()

        existing = [p for p in paths if Path(p).is_file()][:4]
        has_recent = bool(existing)
        self._recent_heading.setVisible(has_recent)
        self._recent_container.setVisible(has_recent)
        for path_str in existing:
            p = Path(path_str)
            btn = QPushButton(p.name, self._recent_container)
            btn.setProperty("variant", "ghost")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(path_str)
            btn.setStyleSheet(
                f"QPushButton {{ text-align: left; padding: 4px 8px; color: {TEXT_SECONDARY}; }}"
            )
            btn.clicked.connect(
                lambda _c=False, target=path_str: self.recent_file_clicked.emit(target)
            )
            self._recent_layout.addWidget(btn)
