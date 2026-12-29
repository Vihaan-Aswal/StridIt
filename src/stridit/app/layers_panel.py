"""Subject layers panel: compact SVG icon toggles, stale-matte dot, and CRUD (FR-Y09)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import (
    QColorDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import show_confirm
from stridit.app.ui.icons import make_icon
from stridit.app.ui.primitives import SectionDivider
from stridit.app.ui.tokens import (
    ACCENT_PRIMARY,
    ACCENT_SUBTLE,
    BG_ELEVATED,
    BG_HOVER,
    BORDER_DEFAULT,
    RADIUS_LG,
    RADIUS_SM,
    SEMANTIC_WARNING,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from stridit.pipeline.project import (
    SubjectLayer,
    default_layer_color,
    default_subject_layer,
    resolve_active_obj_id,
)

_NAME_BTN_STYLE = (
    f"QPushButton {{ padding: 1px 4px; border: none; border-radius: 0px; "
    f"background: transparent; color: {TEXT_SECONDARY}; "
    "font-size: 11px; text-align: left; }\n"
    f"QPushButton:hover:enabled {{ color: {TEXT_PRIMARY}; "
    "background: transparent; border: none; }\n"
    "QPushButton:checked { color: #FFFFFF; font-weight: 600; "
    "background: transparent; border: none; }"
)

_ICON_TOGGLE_STYLE = (
    f"QPushButton {{ padding: 0px; border: none; border-radius: {RADIUS_SM}px; "
    "background: transparent; }\n"
    f"QPushButton:hover:enabled {{ background-color: {BG_HOVER}; border: none; }}\n"
    "QPushButton:checked { background: transparent; border: none; }"
)


def _color_hex(color_rgb: tuple[int, int, int]) -> str:
    r, g, b = color_rgb
    return f"#{r:02x}{g:02x}{b:02x}"


_STUDIO_SWATCH_PALETTE: tuple[tuple[int, int, int], ...] = (
    (235, 55, 55),
    (59, 130, 246),
    (34, 197, 94),
    (245, 158, 11),
    (168, 85, 247),
    (6, 182, 212),
    (236, 72, 153),
    (250, 204, 21),
)


class _InlineRenameEdit(QLineEdit):
    """Compact inline rename editor: Enter/focus-out commits, Escape cancels."""

    cancelled = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.cancelled.emit()
            event.accept()
            return
        super().keyPressEvent(event)


class _ColorSwatchPopover(QFrame):
    """Dark frameless studio swatch popover with optional Custom color fallback."""

    color_selected = Signal(object)  # tuple[int, int, int]

    def __init__(
        self,
        current_rgb: tuple[int, int, int],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("colorSwatchPopover")
        self.setStyleSheet(
            f"QFrame#colorSwatchPopover {{ background-color: {BG_ELEVATED}; "
            f"border: 1px solid {BORDER_DEFAULT}; border-radius: {RADIUS_LG}px; }}"
        )
        self._current_rgb = current_rgb
        self.swatch_buttons: list[QPushButton] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 8)
        root.setSpacing(8)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        for idx, rgb in enumerate(_STUDIO_SWATCH_PALETTE):
            btn = QPushButton(self)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setFixedSize(22, 22)
            is_cur = rgb == current_rgb
            border = f"2px solid {TEXT_PRIMARY}" if is_cur else f"1px solid {BORDER_DEFAULT}"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {_color_hex(rgb)}; "
                f"border: {border}; border-radius: 11px; padding: 0px; }}"
            )
            btn.clicked.connect(lambda _c=False, c=rgb: self._pick(c))
            grid.addWidget(btn, idx // 4, idx % 4)
            self.swatch_buttons.append(btn)
        root.addLayout(grid)

        self.custom_btn = QPushButton("Custom…", self)
        self.custom_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.custom_btn.setProperty("variant", "ghost")
        self.custom_btn.setFixedHeight(22)
        self.custom_btn.clicked.connect(self._on_custom)
        root.addWidget(self.custom_btn)

    def _pick(self, rgb: tuple[int, int, int]) -> None:
        self.color_selected.emit(rgb)
        self.close()

    def _on_custom(self) -> None:
        chosen = QColorDialog.getColor(QColor(*self._current_rgb), self, "Layer Color")
        if chosen.isValid():
            self.color_selected.emit((chosen.red(), chosen.green(), chosen.blue()))
        self.close()


class _DoubleClickFilter(QObject):
    """Forward double-click on a layer name button to rename."""

    def __init__(self, obj_id: int, panel: LayersPanel, parent: QObject | None = None) -> None:
        super().__init__(parent if parent is not None else panel)
        self._obj_id = obj_id
        self._panel = panel

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.MouseButtonDblClick:
            self._panel.set_active_layer(self._obj_id)
            self._panel._on_rename_clicked()
            return True
        return super().eventFilter(watched, event)


class LayersPanel(QFrame):
    """Compact dark-theme subject-layer list synced with ``MainWindow`` layer state."""

    layers_changed = Signal(object, int)  # (tuple[SubjectLayer, ...], active_obj_id)
    active_changed = Signal(int)
    layer_deleted = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumHeight(86)
        self.setMaximumHeight(140)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 6)
        outer.setSpacing(4)

        actions_host = QWidget(self)
        actions_row = QHBoxLayout(actions_host)
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(2)

        self.add_btn = QPushButton("", actions_host)
        self.add_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_btn.setToolTip("Add subject layer (Ctrl+Shift+N)")
        self.add_btn.setAccessibleName("Add subject layer")
        self.add_btn.setFixedSize(22, 22)
        self.add_btn.setIcon(make_icon("plus", 13))
        self.add_btn.setIconSize(QSize(13, 13))
        self.add_btn.setProperty("variant", "ghost")
        self.add_btn.clicked.connect(lambda _checked=False: self.add_layer())
        actions_row.addWidget(self.add_btn)

        self.rename_btn = QPushButton("", actions_host)
        self.rename_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rename_btn.setToolTip("Rename active layer (F2)")
        self.rename_btn.setAccessibleName("Rename active layer")
        self.rename_btn.setFixedSize(22, 22)
        self.rename_btn.setIcon(make_icon("pencil", 12))
        self.rename_btn.setIconSize(QSize(12, 12))
        self.rename_btn.setProperty("variant", "ghost")
        self.rename_btn.clicked.connect(self._on_rename_clicked)
        actions_row.addWidget(self.rename_btn)

        self.delete_btn = QPushButton("", actions_host)
        self.delete_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.delete_btn.setToolTip("Delete active layer")
        self.delete_btn.setAccessibleName("Delete active layer")
        self.delete_btn.setFixedSize(22, 22)
        self.delete_btn.setIcon(make_icon("trash", 12))
        self.delete_btn.setIconSize(QSize(12, 12))
        self.delete_btn.setProperty("variant", "ghost")
        self.delete_btn.clicked.connect(lambda _checked=False: self.delete_layer(confirm=True))
        actions_row.addWidget(self.delete_btn)

        outer.addWidget(
            SectionDivider("Layers", top_hairline=True, action_widget=actions_host, parent=self)
        )

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._rows_widget = QWidget(self._scroll)
        self._rows_layout = QVBoxLayout(self._rows_widget)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(3)
        self._rows_layout.addStretch(1)
        self._scroll.setWidget(self._rows_widget)
        outer.addWidget(self._scroll, stretch=1)

        self._layers: list[SubjectLayer] = [default_subject_layer(1)]
        self._active_obj_id: int = 1
        self._stale_counts: dict[int, int] = {}
        self._syncing: bool = False
        self._last_published_active: int = 1
        self._active_rename_edit: _InlineRenameEdit | None = None
        self._rename_obj_id: int | None = None
        self._color_popover: _ColorSwatchPopover | None = None
        self._row_ids: tuple[int, ...] = ()
        self._row_frames: dict[int, QFrame] = {}
        self._row_layouts: dict[int, QHBoxLayout] = {}
        self.name_buttons: dict[int, QPushButton] = {}
        self.visibility_buttons: dict[int, QPushButton] = {}
        self.lock_buttons: dict[int, QPushButton] = {}
        self.swatch_buttons: dict[int, QPushButton] = {}
        self.stale_dots: dict[int, QLabel] = {}
        self._rebuild_rows()

    # -- state accessors -----------------------------------------------------

    def layers(self) -> tuple[SubjectLayer, ...]:
        return tuple(self._layers)

    def active_obj_id(self) -> int:
        return self._active_obj_id

    def layer_by_id(self, obj_id: int) -> SubjectLayer | None:
        for layer in self._layers:
            if layer.obj_id == obj_id:
                return layer
        return None

    def set_stale_layers(self, stale_counts: dict[int, int]) -> None:
        """Update per-layer stale-matte amber dot indicators."""
        cleaned = {oid: cnt for oid, cnt in stale_counts.items() if cnt > 0}
        if cleaned == self._stale_counts:
            return
        self._stale_counts = cleaned
        for oid, dot in self.stale_dots.items():
            cnt = self._stale_counts.get(oid, 0)
            dot.setVisible(cnt > 0)
            if cnt > 0:
                dot.setToolTip(f"{cnt} stale matte frame(s) — run Refine Matte")

    def set_layers(
        self, layers: tuple[SubjectLayer, ...] | list[SubjectLayer], active_obj_id: int
    ) -> None:
        """Programmatically sync rows without emitting change signals."""
        self._syncing = True
        try:
            self._layers = list(layers) if layers else [default_subject_layer(1)]
            self._active_obj_id = resolve_active_obj_id(tuple(self._layers), active_obj_id)
            self._last_published_active = self._active_obj_id
            self._rebuild_rows()
        finally:
            self._syncing = False

    # -- mutations -----------------------------------------------------------

    def add_layer(self) -> SubjectLayer:
        next_id = max((layer.obj_id for layer in self._layers), default=0) + 1
        layer = SubjectLayer(
            obj_id=next_id,
            name=f"Subject {next_id}",
            color_rgb=default_layer_color(next_id),
        )
        self._layers.append(layer)
        self._active_obj_id = next_id
        self._rebuild_rows()
        self._publish()
        return layer

    def delete_layer(
        self, obj_id: int | None = None, *, confirm: bool = False
    ) -> SubjectLayer | None:
        target = self._active_obj_id if obj_id is None else obj_id
        if len(self._layers) <= 1:
            return None
        removed = self.layer_by_id(target)
        if removed is None:
            return None
        if confirm and not show_confirm(
            self,
            "Delete Layer",
            f"Delete layer '{removed.name}'?\n\n"
            "All masks and undo history for this layer will be permanently removed.",
            confirm_text="Delete",
            cancel_text="Cancel",
            danger=True,
        ):
            return None
        was_active = target == self._active_obj_id
        self._layers = [layer for layer in self._layers if layer.obj_id != target]
        if was_active:
            self._active_obj_id = self._layers[0].obj_id
        self._rebuild_rows()
        self.layer_deleted.emit(target)
        self._publish()
        return removed

    def set_active_layer(self, obj_id: int) -> bool:
        if self.layer_by_id(obj_id) is None or obj_id == self._active_obj_id:
            return False
        self._active_obj_id = obj_id
        self._rebuild_rows()
        self._publish()
        return True

    def rename_layer(self, obj_id: int, name: str) -> bool:
        cleaned = name.strip()
        layer = self.layer_by_id(obj_id)
        if layer is None or not cleaned or cleaned == layer.name:
            return False
        self._replace_layer(
            SubjectLayer(layer.obj_id, cleaned, layer.color_rgb, layer.visible, layer.locked)
        )
        return True

    def set_layer_visible(self, obj_id: int, visible: bool) -> bool:
        layer = self.layer_by_id(obj_id)
        if layer is None or layer.visible == visible:
            return False
        self._replace_layer(
            SubjectLayer(layer.obj_id, layer.name, layer.color_rgb, visible, layer.locked)
        )
        return True

    def set_layer_locked(self, obj_id: int, locked: bool) -> bool:
        layer = self.layer_by_id(obj_id)
        if layer is None or layer.locked == locked:
            return False
        self._replace_layer(
            SubjectLayer(layer.obj_id, layer.name, layer.color_rgb, layer.visible, locked)
        )
        return True

    def set_layer_color(self, obj_id: int, color_rgb: tuple[int, int, int]) -> bool:
        layer = self.layer_by_id(obj_id)
        if layer is None or tuple(color_rgb) == layer.color_rgb:
            return False
        checked = (int(color_rgb[0]), int(color_rgb[1]), int(color_rgb[2]))
        self._replace_layer(
            SubjectLayer(layer.obj_id, layer.name, checked, layer.visible, layer.locked)
        )
        return True

    # -- internals -----------------------------------------------------------

    def _replace_layer(self, updated: SubjectLayer) -> None:
        self._layers = [
            updated if layer.obj_id == updated.obj_id else layer for layer in self._layers
        ]
        self._rebuild_rows()
        self._publish()

    def _publish(self) -> None:
        if self._syncing:
            return
        self.layers_changed.emit(tuple(self._layers), self._active_obj_id)
        if self._active_obj_id != self._last_published_active:
            self._last_published_active = self._active_obj_id
            self.active_changed.emit(self._active_obj_id)

    def start_inline_rename(self, obj_id: int | None = None) -> QLineEdit | None:
        """Replace the target layer's name button with an inline QLineEdit."""
        target = self._active_obj_id if obj_id is None else obj_id
        layer = self.layer_by_id(target)
        row_layout = self._row_layouts.get(target)
        name_btn = self.name_buttons.get(target)
        if layer is None or row_layout is None or name_btn is None:
            return None
        if self._active_rename_edit is not None:
            self._cancel_inline_rename()

        edit = _InlineRenameEdit(layer.name, name_btn.parentWidget())
        edit.setFixedHeight(22)
        edit.selectAll()
        self._active_rename_edit = edit
        self._rename_obj_id = target

        idx = row_layout.indexOf(name_btn)
        name_btn.setVisible(False)
        row_layout.insertWidget(max(0, idx), edit, stretch=1)
        edit.setFocus()

        edit.returnPressed.connect(self._commit_inline_rename)
        edit.editingFinished.connect(self._commit_inline_rename)
        edit.cancelled.connect(self._cancel_inline_rename)
        return edit

    def _commit_inline_rename(self) -> None:
        edit = self._active_rename_edit
        target = self._rename_obj_id
        if edit is None or target is None:
            return
        text = edit.text()
        self._active_rename_edit = None
        self._rename_obj_id = None
        if not self.rename_layer(target, text):
            self._rebuild_rows()

    def _cancel_inline_rename(self) -> None:
        if self._active_rename_edit is None:
            return
        self._active_rename_edit = None
        self._rename_obj_id = None
        self._rebuild_rows()

    def _on_rename_clicked(self) -> None:
        self.start_inline_rename(self._active_obj_id)

    def _on_swatch_clicked(self, obj_id: int) -> None:
        layer = self.layer_by_id(obj_id)
        swatch_btn = self.swatch_buttons.get(obj_id)
        if layer is None:
            return
        if self._color_popover is not None:
            self._color_popover.close()
        pop = _ColorSwatchPopover(layer.color_rgb, self)
        pop.color_selected.connect(lambda rgb, oid=obj_id: self.set_layer_color(oid, rgb))
        self._color_popover = pop
        if swatch_btn is not None:
            pos = swatch_btn.mapToGlobal(QPoint(0, swatch_btn.height() + 4))
            pop.move(pos)
        pop.show()

    def _rebuild_rows(self) -> None:
        self._active_rename_edit = None
        self._rename_obj_id = None
        new_ids = tuple(layer.obj_id for layer in self._layers)
        if self._row_ids == new_ids and set(self._row_frames.keys()) == set(new_ids):
            for layer in self._layers:
                oid = layer.obj_id
                is_active = oid == self._active_obj_id
                row = self._row_frames[oid]
                if is_active:
                    row.setStyleSheet(
                        f"QFrame {{ background-color: {ACCENT_SUBTLE}; "
                        f"border: none; border-left: 2px solid {ACCENT_PRIMARY}; "
                        f"border-radius: {RADIUS_SM}px; }}"
                    )
                else:
                    row.setStyleSheet(
                        f"QFrame {{ background-color: transparent; border: none; "
                        f"border-radius: {RADIUS_SM}px; }}\n"
                        f"QFrame:hover {{ background-color: {BG_HOVER}; }}"
                    )
                swatch = self.swatch_buttons[oid]
                swatch.setToolTip(f"Layer color for {layer.name}")
                swatch.setAccessibleName(f"Layer color for {layer.name}")
                swatch.setStyleSheet(
                    f"QPushButton {{ background-color: {_color_hex(layer.color_rgb)}; "
                    f"border: 1px solid {BORDER_DEFAULT}; border-radius: 7px; padding: 0px; }}"
                )
                name_btn = self.name_buttons[oid]
                name_btn.setText(layer.name)
                name_btn.setToolTip(f"{layer.name} (double-click to rename)")
                name_btn.setAccessibleName(f"Make {layer.name} active")
                name_btn.setChecked(is_active)
                stale_dot = self.stale_dots[oid]
                stale_cnt = self._stale_counts.get(oid, 0)
                stale_dot.setVisible(stale_cnt > 0)
                stale_dot.setToolTip(
                    f"{stale_cnt} stale matte frame(s) — run Refine Matte" if stale_cnt > 0 else ""
                )
                vis_btn = self.visibility_buttons[oid]
                vis_btn.setAccessibleName(f"Toggle visibility for {layer.name}")
                vis_btn.setChecked(layer.visible)
                vis_btn.setIcon(
                    make_icon(
                        "eye" if layer.visible else "eye-off",
                        13,
                        TEXT_PRIMARY if layer.visible else TEXT_MUTED,
                    )
                )
                lock_btn = self.lock_buttons[oid]
                lock_btn.setAccessibleName(f"Toggle lock for {layer.name}")
                lock_btn.setChecked(layer.locked)
                lock_btn.setIcon(
                    make_icon(
                        "lock" if layer.locked else "unlock",
                        13,
                        SEMANTIC_WARNING if layer.locked else TEXT_MUTED,
                    )
                )
            self.delete_btn.setEnabled(len(self._layers) > 1)
            return

        while self._rows_layout.count() > 1:
            item = self._rows_layout.takeAt(0)
            if item is None:
                break
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._row_ids = new_ids
        self._row_frames = {}
        self._row_layouts = {}
        self.name_buttons = {}
        self.visibility_buttons = {}
        self.lock_buttons = {}
        self.swatch_buttons = {}
        self.stale_dots = {}

        for layer in self._layers:
            is_active = layer.obj_id == self._active_obj_id
            row = QFrame(self._rows_widget)
            if is_active:
                row.setStyleSheet(
                    f"QFrame {{ background-color: {ACCENT_SUBTLE}; "
                    f"border: none; border-left: 2px solid {ACCENT_PRIMARY}; "
                    f"border-radius: {RADIUS_SM}px; }}"
                )
            else:
                row.setStyleSheet(
                    f"QFrame {{ background-color: transparent; border: none; "
                    f"border-radius: {RADIUS_SM}px; }}\n"
                    f"QFrame:hover {{ background-color: {BG_HOVER}; }}"
                )
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(6, 2, 4, 2)
            row_layout.setSpacing(4)
            self._row_layouts[layer.obj_id] = row_layout

            swatch = QPushButton(row)
            swatch.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            swatch.setFixedSize(14, 14)
            swatch.setToolTip(f"Layer color for {layer.name}")
            swatch.setAccessibleName(f"Layer color for {layer.name}")
            swatch.setStyleSheet(
                f"QPushButton {{ background-color: {_color_hex(layer.color_rgb)}; "
                f"border: 1px solid {BORDER_DEFAULT}; border-radius: 7px; padding: 0px; }}"
            )
            swatch.clicked.connect(lambda _c=False, oid=layer.obj_id: self._on_swatch_clicked(oid))
            row_layout.addWidget(swatch)
            self.swatch_buttons[layer.obj_id] = swatch

            name_btn = QPushButton(layer.name, row)
            name_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            name_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            name_btn.setMinimumWidth(40)
            name_btn.setToolTip(f"{layer.name} (double-click to rename)")
            name_btn.setAccessibleName(f"Make {layer.name} active")
            name_btn.setCheckable(True)
            name_btn.setChecked(layer.obj_id == self._active_obj_id)
            name_btn.setFixedHeight(24)
            name_btn.setStyleSheet(_NAME_BTN_STYLE)
            name_btn.clicked.connect(lambda _c=False, oid=layer.obj_id: self.set_active_layer(oid))
            dbl_filter = _DoubleClickFilter(layer.obj_id, self, name_btn)
            name_btn.installEventFilter(dbl_filter)
            row_layout.addWidget(name_btn, stretch=1)
            self.name_buttons[layer.obj_id] = name_btn
            self._row_frames[layer.obj_id] = row

            stale_dot = QLabel("●", row)
            stale_cnt = self._stale_counts.get(layer.obj_id, 0)
            stale_dot.setStyleSheet(
                f"color: {SEMANTIC_WARNING}; font-size: 9px; padding: 0 2px; "
                "background: transparent; border: none;"
            )
            stale_dot.setVisible(stale_cnt > 0)
            if stale_cnt > 0:
                stale_dot.setToolTip(f"{stale_cnt} stale matte frame(s) — run Refine Matte")
            row_layout.addWidget(stale_dot)
            self.stale_dots[layer.obj_id] = stale_dot

            vis_btn = QPushButton("", row)
            vis_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            vis_btn.setFixedSize(24, 24)
            vis_btn.setToolTip("Toggle layer visibility (V)")
            vis_btn.setAccessibleName(f"Toggle visibility for {layer.name}")
            vis_btn.setCheckable(True)
            vis_btn.setChecked(layer.visible)
            vis_btn.setIcon(
                make_icon(
                    "eye" if layer.visible else "eye-off",
                    13,
                    TEXT_PRIMARY if layer.visible else TEXT_MUTED,
                )
            )
            vis_btn.setIconSize(QSize(13, 13))
            vis_btn.setStyleSheet(_ICON_TOGGLE_STYLE)
            vis_btn.clicked.connect(
                lambda checked, oid=layer.obj_id: self.set_layer_visible(oid, bool(checked))
            )
            row_layout.addWidget(vis_btn)
            self.visibility_buttons[layer.obj_id] = vis_btn

            lock_btn = QPushButton("", row)
            lock_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            lock_btn.setFixedSize(24, 24)
            lock_btn.setToolTip("Toggle layer lock (Shift+L)")
            lock_btn.setAccessibleName(f"Toggle lock for {layer.name}")
            lock_btn.setCheckable(True)
            lock_btn.setChecked(layer.locked)
            lock_btn.setIcon(
                make_icon(
                    "lock" if layer.locked else "unlock",
                    13,
                    SEMANTIC_WARNING if layer.locked else TEXT_MUTED,
                )
            )
            lock_btn.setIconSize(QSize(13, 13))
            lock_btn.setStyleSheet(_ICON_TOGGLE_STYLE)
            lock_btn.clicked.connect(
                lambda checked, oid=layer.obj_id: self.set_layer_locked(oid, bool(checked))
            )
            row_layout.addWidget(lock_btn)
            self.lock_buttons[layer.obj_id] = lock_btn

            self._rows_layout.insertWidget(self._rows_layout.count() - 1, row)

        self.delete_btn.setEnabled(len(self._layers) > 1)
