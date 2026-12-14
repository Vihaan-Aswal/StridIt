"""Subject layers panel: add/delete/rename/select/visibility/lock/color (v0.4 Stage 3C, P6)."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from vmt.pipeline.project import (
    SubjectLayer,
    default_layer_color,
    default_subject_layer,
    resolve_active_obj_id,
)

_ROW_BTN_STYLE = (
    "QPushButton { padding: 3px 6px; border: 1px solid #4a4a55; border-radius: 4px; "
    "background-color: #2d2d34; color: #e2e2e8; font-size: 11px; }\n"
    "QPushButton:hover:enabled { background-color: #3a3a44; border-color: #6b6b7a; }\n"
    "QPushButton:checked { background-color: #2563eb; color: #ffffff; "
    "border: 1px solid #93c5fd; font-weight: bold; }\n"
    "QPushButton:disabled { color: #70707c; background-color: #222228; border-color: #33333c; }"
)
_NAME_BTN_STYLE = (
    "QPushButton { padding: 3px 6px; border: 1px solid #3a3a44; border-radius: 4px; "
    "background-color: #26262e; color: #c8c8d4; font-size: 11px; text-align: left; }\n"
    "QPushButton:hover:enabled { background-color: #343440; }\n"
    "QPushButton:checked { background-color: #2b3a55; color: #ffffff; "
    "border: 1px solid #93c5fd; font-weight: bold; }"
)


def _color_hex(color_rgb: tuple[int, int, int]) -> str:
    r, g, b = color_rgb
    return f"#{r:02x}{g:02x}{b:02x}"


class LayersPanel(QFrame):
    """Compact dark-theme subject-layer list synced with ``MainWindow`` layer state."""

    layers_changed = Signal(object, int)  # (tuple[SubjectLayer, ...], active_obj_id)
    active_changed = Signal(int)
    layer_deleted = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumWidth(170)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        heading = QLabel("LAYERS", self)
        heading.setStyleSheet("font-weight: bold;")
        outer.addWidget(heading)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setMinimumHeight(84)

        self._rows_widget = QWidget(self._scroll)
        self._rows_layout = QVBoxLayout(self._rows_widget)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        self._rows_layout.addStretch(1)
        self._scroll.setWidget(self._rows_widget)
        outer.addWidget(self._scroll, stretch=1)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(4)
        self.add_btn = QPushButton("+", self)
        self.add_btn.setToolTip("Add subject layer")
        self.add_btn.setAccessibleName("Add subject layer")
        self.add_btn.setFixedWidth(30)
        self.add_btn.setStyleSheet(_ROW_BTN_STYLE)
        self.add_btn.clicked.connect(lambda _checked=False: self.add_layer())
        footer.addWidget(self.add_btn)

        self.rename_btn = QPushButton("Rename", self)
        self.rename_btn.setToolTip("Rename active layer")
        self.rename_btn.setAccessibleName("Rename active layer")
        self.rename_btn.setStyleSheet(_ROW_BTN_STYLE)
        self.rename_btn.clicked.connect(self._on_rename_clicked)
        footer.addWidget(self.rename_btn, stretch=1)

        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.setToolTip("Delete active layer")
        self.delete_btn.setAccessibleName("Delete active layer")
        self.delete_btn.setStyleSheet(_ROW_BTN_STYLE)
        self.delete_btn.clicked.connect(lambda _checked=False: self.delete_layer())
        footer.addWidget(self.delete_btn)
        outer.addLayout(footer)

        self._layers: list[SubjectLayer] = [default_subject_layer(1)]
        self._active_obj_id: int = 1
        self._syncing: bool = False
        self._last_published_active: int = 1
        self.name_buttons: dict[int, QPushButton] = {}
        self.visibility_buttons: dict[int, QPushButton] = {}
        self.lock_buttons: dict[int, QPushButton] = {}
        self.swatch_buttons: dict[int, QPushButton] = {}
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
        for layer in self._layers:
            row = QWidget(self._rows_widget)
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(4)

            swatch = QPushButton(row)
            swatch.setFixedSize(20, 20)
            swatch.setToolTip(f"Layer color for {layer.name}")
            swatch.setAccessibleName(f"Layer color for {layer.name}")
            swatch.setStyleSheet(
                f"QPushButton {{ background-color: {_color_hex(layer.color_rgb)}; "
                "border: 1px solid #6b6b7a; border-radius: 4px; padding: 0px; }"
            )
            swatch.clicked.connect(lambda _c=False, oid=layer.obj_id: self._on_swatch_clicked(oid))
            row_layout.addWidget(swatch)
            self.swatch_buttons[layer.obj_id] = swatch

            name_btn = QPushButton(layer.name, row)
            name_btn.setToolTip("Make active layer")
            name_btn.setAccessibleName(f"Make {layer.name} active")
            name_btn.setCheckable(True)
            name_btn.setChecked(layer.obj_id == self._active_obj_id)
            name_btn.setStyleSheet(_NAME_BTN_STYLE)
            name_btn.clicked.connect(lambda _c=False, oid=layer.obj_id: self.set_active_layer(oid))
            row_layout.addWidget(name_btn, stretch=1)
            self.name_buttons[layer.obj_id] = name_btn

            vis_btn = QPushButton("Vis", row)
            vis_btn.setToolTip("Toggle layer visibility")
            vis_btn.setAccessibleName(f"Toggle visibility for {layer.name}")
            vis_btn.setCheckable(True)
            vis_btn.setChecked(layer.visible)
            vis_btn.setStyleSheet(_ROW_BTN_STYLE)
            vis_btn.clicked.connect(
                lambda _c=False, oid=layer.obj_id, v=layer.visible: self.set_layer_visible(
                    oid, not v
                )
            )
            row_layout.addWidget(vis_btn)
            self.visibility_buttons[layer.obj_id] = vis_btn

            lock_btn = QPushButton("Lock", row)
            lock_btn.setToolTip("Toggle layer lock")
            lock_btn.setAccessibleName(f"Toggle lock for {layer.name}")
            lock_btn.setCheckable(True)
            lock_btn.setChecked(layer.locked)
            lock_btn.setStyleSheet(_ROW_BTN_STYLE)
            lock_btn.clicked.connect(
                lambda _c=False, oid=layer.obj_id, lk=layer.locked: self.set_layer_locked(
                    oid, not lk
                )
            )
            row_layout.addWidget(lock_btn)
            self.lock_buttons[layer.obj_id] = lock_btn

            self._rows_layout.insertWidget(self._rows_layout.count() - 1, row)

        self.delete_btn.setEnabled(len(self._layers) > 1)
        self.rename_btn.setEnabled(bool(self._layers))
