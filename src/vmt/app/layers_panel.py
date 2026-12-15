"""Subject layers panel: compact SVG icon toggles, stale-matte dot, and CRUD (FR-Y09)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.icons import make_icon
from vmt.app.ui.tokens import (
    ACCENT_PRIMARY,
    ACCENT_SUBTLE,
    BG_ELEVATED,
    BG_HOVER,
    BORDER_DEFAULT,
    BORDER_SUBTLE,
    RADIUS_SM,
    SEMANTIC_WARNING,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from vmt.pipeline.project import (
    SubjectLayer,
    default_layer_color,
    default_subject_layer,
    resolve_active_obj_id,
)

_NAME_BTN_STYLE = (
    f"QPushButton {{ padding: 2px 4px; border: none; border-radius: {RADIUS_SM}px; "
    f"background-color: transparent; color: {TEXT_SECONDARY}; "
    "font-size: 11px; text-align: left; }\n"
    f"QPushButton:hover:enabled {{ color: {TEXT_PRIMARY}; }}\n"
    "QPushButton:checked { color: #FFFFFF; font-weight: 600; "
    "background-color: transparent; border: none; }"
)

_ICON_TOGGLE_STYLE = (
    f"QPushButton {{ padding: 0px; border: 1px solid transparent; border-radius: {RADIUS_SM}px; "
    "background-color: transparent; }\n"
    f"QPushButton:hover:enabled {{ background-color: {BG_HOVER}; "
    f"border-color: {BORDER_DEFAULT}; }}\n"
    f"QPushButton:checked {{ background-color: {BG_ELEVATED}; border-color: {BORDER_SUBTLE}; }}"
)


def _color_hex(color_rgb: tuple[int, int, int]) -> str:
    r, g, b = color_rgb
    return f"#{r:02x}{g:02x}{b:02x}"


class _DoubleClickFilter(QObject):
    """Forward double-click on a layer name button to rename."""

    def __init__(self, obj_id: int, panel: LayersPanel) -> None:
        super().__init__(panel)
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
        self.setProperty("role", "card")
        self.setMinimumHeight(118)
        self.setMaximumHeight(168)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 6, 8, 6)
        outer.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(4)

        heading = QLabel("LAYERS", self)
        heading.setProperty("role", "section-title")
        header.addWidget(heading, stretch=1)

        self.add_btn = QPushButton("+", self)
        self.add_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_btn.setToolTip("Add subject layer (Ctrl+Shift+N)")
        self.add_btn.setAccessibleName("Add subject layer")
        self.add_btn.setFixedSize(24, 22)
        self.add_btn.setIcon(make_icon("plus", 13))
        self.add_btn.setIconSize(QSize(13, 13))
        self.add_btn.setText("")
        self.add_btn.setProperty("variant", "subtle")
        self.add_btn.clicked.connect(lambda _checked=False: self.add_layer())
        header.addWidget(self.add_btn)

        self.rename_btn = QPushButton("", self)
        self.rename_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.rename_btn.setToolTip("Rename active layer (F2)")
        self.rename_btn.setAccessibleName("Rename active layer")
        self.rename_btn.setFixedSize(24, 22)
        self.rename_btn.setIcon(make_icon("pencil", 12))
        self.rename_btn.setIconSize(QSize(12, 12))
        self.rename_btn.setProperty("variant", "subtle")
        self.rename_btn.clicked.connect(self._on_rename_clicked)
        header.addWidget(self.rename_btn)

        self.delete_btn = QPushButton("", self)
        self.delete_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.delete_btn.setToolTip("Delete active layer")
        self.delete_btn.setAccessibleName("Delete active layer")
        self.delete_btn.setFixedSize(24, 22)
        self.delete_btn.setIcon(make_icon("trash", 12))
        self.delete_btn.setIconSize(QSize(12, 12))
        self.delete_btn.setProperty("variant", "subtle")
        self.delete_btn.clicked.connect(lambda _checked=False: self.delete_layer())
        header.addWidget(self.delete_btn)
        outer.addLayout(header)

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

    def delete_layer(self, obj_id: int | None = None) -> SubjectLayer | None:
        target = self._active_obj_id if obj_id is None else obj_id
        if len(self._layers) <= 1:
            return None
        removed = self.layer_by_id(target)
        if removed is None:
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

    def _on_rename_clicked(self) -> None:
        layer = self.layer_by_id(self._active_obj_id)
        if layer is None:
            return
        text, ok = QInputDialog.getText(self, "Rename Layer", "Layer name:", text=layer.name)
        if ok:
            self.rename_layer(layer.obj_id, text)

    def _on_swatch_clicked(self, obj_id: int) -> None:
        layer = self.layer_by_id(obj_id)
        if layer is None:
            return
        chosen = QColorDialog.getColor(QColor(*layer.color_rgb), self, "Layer Color")
        if chosen.isValid():
            self.set_layer_color(obj_id, (chosen.red(), chosen.green(), chosen.blue()))

    def _rebuild_rows(self) -> None:
        while self._rows_layout.count() > 1:
            item = self._rows_layout.takeAt(0)
            if item is None:
                break
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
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
            dbl_filter = _DoubleClickFilter(layer.obj_id, self)
            name_btn.installEventFilter(dbl_filter)
            row_layout.addWidget(name_btn, stretch=1)
            self.name_buttons[layer.obj_id] = name_btn

            stale_dot = QLabel("●", row)
            stale_cnt = self._stale_counts.get(layer.obj_id, 0)
            stale_dot.setStyleSheet(f"color: {SEMANTIC_WARNING}; font-size: 9px; padding: 0 2px;")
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
