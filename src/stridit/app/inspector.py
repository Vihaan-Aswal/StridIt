"""Right Studio Dock: Pinned Pipeline Card, Layers, and scrollable Inspector (M1-11, FR-Y09)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.icons import make_icon
from stridit.app.ui.primitives import Divider, JumpSlider, SegmentedControl, make_mono_font
from stridit.app.ui.tokens import BG_SURFACE, BORDER_SUBTLE, TEXT_SECONDARY
from stridit.core.errors import MessageKey, format_user_message
from stridit.pipeline.compositing import EdgeSettings


def _format_fps_display(r_fps: str, avg_fps: str, vfr: bool) -> str:
    """Format rational FFprobe frame rate strings into clean editor labels."""
    raw = avg_fps if vfr and avg_fps not in {"", "0/0", "N/A"} else r_fps
    try:
        val = float(Fraction(raw))
        if val > 0.0:
            base = f"{round(val)} fps" if abs(val - round(val)) < 1e-3 else f"{val:.2f} fps"
            return f"{base} (VFR)" if vfr else base
    except (ValueError, ZeroDivisionError):
        pass
    return f"{raw} (VFR)" if vfr else raw


class InspectorPanel(QFrame):
    """Right Studio Dock hosting optional pinned Pipeline + Layers + scrollable Inspector."""

    edge_settings_changed = Signal(object)  # EdgeSettings
    clip_meta_toggled = Signal(bool)  # collapsed state

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("rightStudioDock")
        self.setProperty("role", "panel")
        self.setMinimumWidth(260)
        self.setStyleSheet(
            f"QFrame#rightStudioDock {{ background-color: {BG_SURFACE}; border: none; "
            f"border-left: 1px solid {BORDER_SUBTLE}; border-radius: 0px; }}"
        )

        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(0, 0, 0, 0)
        self._outer.setSpacing(0)

        # Optional dock slots populated by MainWindow (Pipeline pinned top, Layers middle)
        self._dock_top_slot = QVBoxLayout()
        self._dock_top_slot.setContentsMargins(0, 0, 0, 0)
        self._dock_top_slot.setSpacing(0)
        self._outer.addLayout(self._dock_top_slot)

        self._outer.addWidget(Divider(Qt.Orientation.Horizontal, self))

        # 2-Tab Segmented Inspector Header (solves 1280x720 vertical clipping cleanly)
        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(8, 6, 8, 4)
        tab_row.setSpacing(6)

        self.inspector_tabs = SegmentedControl(
            [("edge", "Edge Finishing"), ("info", "Clip Info")],
            default_key="edge",
            button_height=22,
            accent_active=False,
            parent=self,
        )
        self.inspector_tabs.changed.connect(self._on_inspector_tab_changed)
        tab_row.addWidget(self.inspector_tabs)
        tab_row.addStretch(1)

        self.reset_edge_btn = QPushButton("Reset", self)
        self.reset_edge_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_edge_btn.setIcon(make_icon("rotate-ccw", 12, TEXT_SECONDARY))
        self.reset_edge_btn.setIconSize(QSize(12, 12))
        self.reset_edge_btn.setProperty("variant", "ghost")
        self.reset_edge_btn.setFixedHeight(22)
        self.reset_edge_btn.setToolTip("Reset Edge Finishing to defaults")
        self.reset_edge_btn.clicked.connect(self.reset_edge_settings)
        tab_row.addWidget(self.reset_edge_btn)
        self._outer.addLayout(tab_row)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._inspector_stack = QStackedWidget(self._scroll)

        # Page 0: Edge Finishing (flat hairline section, zero nested card box)
        edge_page = QWidget(self._inspector_stack)
        edge_layout = QVBoxLayout(edge_page)
        edge_layout.setContentsMargins(8, 4, 8, 8)
        edge_layout.setSpacing(6)

        mono = make_mono_font(8)

        def _slider_row(
            label_text: str,
            min_v: int,
            max_v: int,
            default_v: int,
            initial_txt: str,
            *,
            neutral_v: int | None = None,
            tooltip: str = "",
        ) -> tuple[QLabel, JumpSlider]:
            hdr = QHBoxLayout()
            hdr.setContentsMargins(0, 0, 0, 0)
            name_lbl = QLabel(label_text, edge_page)
            name_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
            val_lbl = QLabel(initial_txt, edge_page)
            val_lbl.setFont(mono)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            hdr.addWidget(name_lbl)
            hdr.addStretch(1)
            hdr.addWidget(val_lbl)
            edge_layout.addLayout(hdr)

            slider = JumpSlider(
                Qt.Orientation.Horizontal,
                edge_page,
                default_value=default_v,
                neutral_value=neutral_v,
            )
            slider.setRange(min_v, max_v)
            slider.setValue(default_v)
            slider.setToolTip(tooltip or f"{label_text} (double-click to reset)")
            slider.valueChanged.connect(self._on_edge_control_changed)
            edge_layout.addWidget(slider)
            return val_lbl, slider

        self.feather_label, self.feather_slider = _slider_row(
            "Feather",
            0,
            40,
            0,
            "0.0 px",
            tooltip=(
                "Softens mask edges in pixels for smoother compositing (double-click to reset)."
            ),
        )
        self.choke_label, self.choke_slider = _slider_row(
            "Choke",
            -20,
            20,
            0,
            "0.0 px",
            neutral_v=0,
            tooltip=(
                "Shrinks (-) or expands (+) the mask edge to trim background halos "
                "(double-click to reset)."
            ),
        )
        self.gamma_label, self.gamma_slider = _slider_row(
            "Gamma",
            25,
            400,
            100,
            "1.00",
            neutral_v=100,
            tooltip=(
                "Adjusts semi-transparent edge density: below 1.0 tightens wispy edges, "
                "above 1.0 boosts soft hair alpha (double-click to reset)."
            ),
        )

        self.defringe_check = QCheckBox("De-fringe Preview", edge_page)
        self.defringe_check.setToolTip(
            "Estimate clean foreground colors in Checker / Green / Magenta BG modes (CPU-only)."
        )
        self.defringe_check.stateChanged.connect(self._on_edge_control_changed)
        edge_layout.addWidget(self.defringe_check)

        # Warnings section (hidden completely when zero warnings)
        self._warnings_container = QWidget(edge_page)
        self._warnings_layout = QVBoxLayout(self._warnings_container)
        self._warnings_layout.setContentsMargins(0, 4, 0, 0)
        self._warnings_layout.setSpacing(4)
        self._warnings_container.setVisible(False)
        edge_layout.addWidget(self._warnings_container)
        edge_layout.addStretch(1)

        self._edge_card = edge_page
        self._inspector_stack.addWidget(edge_page)

        # Page 1: Clip Info (flat humanized metadata form)
        self._meta_body = QWidget(self._inspector_stack)
        self._form = QFormLayout(self._meta_body)
        self._form.setContentsMargins(8, 4, 8, 8)
        self._form.setSpacing(5)
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self._form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        self._fields: dict[str, QLabel] = {}
        for key, label_text in (
            ("file", "File"),
            ("codec", "Codec"),
            ("resolution", "Resolution"),
            ("fps", "Frame rate"),
            ("frames", "Duration"),
            ("pix_fmt", "Color"),
            ("timecode", "Timecode"),
            ("audio", "Audio"),
        ):
            val_label = QLabel("—", self._meta_body)
            val_label.setWordWrap(True)
            val_label.setStyleSheet("font-size: 11px;")
            self._fields[key] = val_label
            self._form.addRow(f"{label_text}:", val_label)
        self._inspector_stack.addWidget(self._meta_body)

        self._scroll.setWidget(self._inspector_stack)
        self._outer.addWidget(self._scroll, stretch=1)

        self.warning_texts: list[str] = []
        self._user_toggled_meta = False
        self.clear()

    def attach_studio_sections(self, pipeline_card: QWidget, layers_panel: QWidget) -> None:
        """Mount the pinned Pipeline section and compact Layers section above the Inspector."""
        self._dock_top_slot.addWidget(pipeline_card)
        self._dock_top_slot.addWidget(layers_panel)

    def _on_inspector_tab_changed(self, key: str) -> None:
        is_info = key == "info"
        self._inspector_stack.setCurrentIndex(1 if is_info else 0)
        self.reset_edge_btn.setVisible(not is_info)
        self._user_toggled_meta = True
        self.clip_meta_toggled.emit(not is_info)

    def set_clip_meta_collapsed(self, collapsed: bool, *, user_initiated: bool = False) -> None:
        if user_initiated:
            self._user_toggled_meta = True
        target = "edge" if collapsed else "info"
        self.inspector_tabs.set_current(target, emit=False)
        self._inspector_stack.setCurrentIndex(0 if collapsed else 1)
        self.reset_edge_btn.setVisible(collapsed)

    def apply_responsive_collapse(self, window_height: int) -> None:
        """Keep Edge Finishing active by default on compact heights unless user switched tabs."""
        if self._user_toggled_meta:
            return
        if window_height < 820:
            self.set_clip_meta_collapsed(True, user_initiated=False)

    def set_clip_loaded(self, loaded: bool) -> None:
        """Dim/disable Edge Finishing controls in Empty State when no clip is open."""
        for w in (
            self.feather_slider,
            self.choke_slider,
            self.gamma_slider,
            self.defringe_check,
            self.reset_edge_btn,
        ):
            w.setEnabled(bool(loaded))

    def clear(self) -> None:
        for lbl in self._fields.values():
            lbl.setText("—")
        self._set_warnings([])
        self.set_clip_loaded(False)

    def set_source_info(self, info: dict[str, Any]) -> None:
        path_str = str(info.get("path", ""))
        self._fields["file"].setText(Path(path_str).name if path_str else "—")

        codec = str(info.get("codec", "unknown"))
        profile = info.get("profile")
        ext = Path(path_str).suffix.lstrip(".").upper() if path_str else ""
        raw_container = str(info.get("container", "")).split(",")[0].strip().upper()
        container = ext or raw_container
        codec_str = f"{codec} ({profile})" if profile else codec
        if container:
            codec_str = f"{codec_str} · {container}"
        self._fields["codec"].setText(codec_str)

        dw = int(info.get("display_w", 0))
        dh = int(info.get("display_h", 0))
        cw = int(info.get("coded_w", 0))
        ch = int(info.get("coded_h", 0))
        rot = int(info.get("rotation", 0))
        res_str = f"{dw} × {dh}"
        if (dw, dh) != (cw, ch) or rot % 360 != 0:
            res_str += f" (coded {cw}×{ch}, rot {rot}°)"
        sar = info.get("sample_aspect_ratio")
        if sar and sar not in {"1:1", "0:1", "N/A"}:
            res_str += f" [SAR {sar}]"
        self._fields["resolution"].setText(res_str)

        r_fps = str(info.get("r_frame_rate", "0/0"))
        avg_fps = str(info.get("avg_frame_rate", r_fps))
        vfr = bool(info.get("vfr", False))
        self._fields["fps"].setText(_format_fps_display(r_fps, avg_fps, vfr))

        frames = int(info.get("frame_count", 0))
        dur = float(info.get("duration_s", 0.0))
        self._fields["frames"].setText(f"{frames} frames · {dur:.2f} s")

        pix = str(info.get("pix_fmt", "unknown"))
        depth = int(info.get("bit_depth", 8))
        self._fields["pix_fmt"].setText(f"{depth}-bit ({pix})")

        tc = info.get("timecode")
        self._fields["timecode"].setText(str(tc) if tc else "None")

        audio = info.get("audio")
        if isinstance(audio, list) and audio:
            a0 = audio[0]
            self._fields["audio"].setText(
                f"{a0.get('codec', '?')} {a0.get('rate', '?')} Hz ({a0.get('channels', '?')} ch)"
            )
        else:
            self._fields["audio"].setText("None")

        raw_warnings = info.get("warnings", [])
        messages: list[str] = []
        if isinstance(raw_warnings, list):
            for code in raw_warnings:
                if code == "vfr":
                    messages.append(format_user_message(MessageKey.VFR_SOURCE))
                elif code == "rotation":
                    messages.append(
                        format_user_message(MessageKey.ROTATION_TAG, deg=rot, w=dw, h=dh)
                    )
                elif code in {"high_bit_depth", "hdr_or_log"}:
                    kind = "10-bit / HDR / Log" if "hdr_or_log" in raw_warnings else f"{depth}-bit"
                    msg = format_user_message(MessageKey.HDR_LOG_OR_10BIT, kind=kind)
                    if msg not in messages:
                        messages.append(msg)
                elif code == "no_color_tags":
                    messages.append(format_user_message(MessageKey.NO_COLOUR_TAGS))
                elif code == "anamorphic":
                    messages.append(
                        f"Anamorphic pixel aspect ratio ({sar or 'non-1:1'}). "
                        "Viewer and matte use pixel dimensions."
                    )
                elif code == "multiple_video_streams":
                    messages.append("Multiple video streams detected; using the first stream.")
                elif code == "start_time_offset":
                    start_time_s = float(info.get("start_time_s", 0.0))
                    messages.append(
                        f"Non-zero start time offset ({start_time_s:+.2f} s). "
                        "Matte exports align to decoded frames starting at 0; "
                        "some editors (e.g. Resolve) may pad container duration."
                    )
        self._set_warnings(messages)

    def _set_warnings(self, messages: list[str]) -> None:
        self.warning_texts = list(messages)
        while self._warnings_layout.count():
            item = self._warnings_layout.takeAt(0)
            if item is not None:
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

        if not messages:
            self._warnings_container.setVisible(False)
            return

        self._warnings_container.setVisible(True)
        for msg in messages:
            badge = QLabel(f"⚠ {msg}", self._warnings_container)
            badge.setWordWrap(True)
            badge.setProperty("callout", "warning")
            self._warnings_layout.addWidget(badge)

    def edge_settings(self) -> EdgeSettings:
        return EdgeSettings(
            feather_px=self.feather_slider.value() * 0.5,
            choke_px=self.choke_slider.value() * 0.5,
            matte_gamma=self.gamma_slider.value() / 100.0,
            defringe_enabled=self.defringe_check.isChecked(),
        )

    def set_edge_settings(self, settings: EdgeSettings, *, emit: bool = False) -> None:
        for w in (self.feather_slider, self.choke_slider, self.gamma_slider, self.defringe_check):
            w.blockSignals(True)
        try:
            self.feather_slider.setValue(int(round(settings.feather_px * 2.0)))
            self.choke_slider.setValue(int(round(settings.choke_px * 2.0)))
            self.gamma_slider.setValue(int(round(settings.matte_gamma * 100.0)))
            self.defringe_check.setChecked(bool(settings.defringe_enabled))
        finally:
            for w in (
                self.feather_slider,
                self.choke_slider,
                self.gamma_slider,
                self.defringe_check,
            ):
                w.blockSignals(False)
        self._sync_edge_labels()
        if emit:
            self.edge_settings_changed.emit(self.edge_settings())

    def reset_edge_settings(self) -> None:
        self.set_edge_settings(EdgeSettings(), emit=True)

    def _sync_edge_labels(self) -> None:
        self.feather_label.setText(f"{self.feather_slider.value() * 0.5:.1f} px")
        self.choke_label.setText(f"{self.choke_slider.value() * 0.5:+.1f} px")
        self.gamma_label.setText(f"{self.gamma_slider.value() / 100.0:.2f}")

    def _on_edge_control_changed(self) -> None:
        self._sync_edge_labels()
        self.edge_settings_changed.emit(self.edge_settings())
