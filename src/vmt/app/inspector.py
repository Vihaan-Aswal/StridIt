"""Media inspector panel displaying SourceInfo and docs/07 §9 warnings (M1-11, FR-M01, FR-M03)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from vmt.core.errors import MessageKey, format_user_message
from vmt.pipeline.compositing import EdgeSettings


class InspectorPanel(QFrame):
    """Right-hand scrollable inspector for source metadata, warnings, and edge finishing."""

    edge_settings_changed = Signal(object)  # EdgeSettings

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumWidth(220)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(6)

        title = QLabel("INSPECTOR", self)
        title.setStyleSheet("font-weight: bold;")
        outer.addWidget(title)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(2, 2, 2, 2)
        content_layout.setSpacing(8)

        self._form = QFormLayout()
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self._form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        self._fields: dict[str, QLabel] = {}
        for key, label_text in (
            ("file", "File"),
            ("codec", "Codec"),
            ("resolution", "Display"),
            ("fps", "Frame rate"),
            ("frames", "Frames"),
            ("pix_fmt", "Pixel fmt"),
            ("timecode", "Timecode"),
            ("audio", "Audio"),
        ):
            val_label = QLabel("—")
            val_label.setWordWrap(True)
            self._fields[key] = val_label
            self._form.addRow(f"{label_text}:", val_label)

        content_layout.addLayout(self._form)

        warnings_heading = QLabel("Warnings", content)
        warnings_heading.setStyleSheet("font-weight: bold;")
        content_layout.addWidget(warnings_heading)

        self._warnings_container = QWidget(content)
        self._warnings_layout = QVBoxLayout(self._warnings_container)
        self._warnings_layout.setContentsMargins(0, 0, 0, 0)
        self._warnings_layout.setSpacing(4)
        content_layout.addWidget(self._warnings_container)

        # v0.3-A: Real-time non-destructive edge finishing & de-fringe preview
        edge_box = QGroupBox("Edge Finishing", content)
        edge_form = QFormLayout(edge_box)
        edge_form.setContentsMargins(6, 6, 6, 6)
        edge_form.setSpacing(6)

        self.feather_label = QLabel("0.0 px", edge_box)
        self.feather_slider = QSlider(Qt.Orientation.Horizontal, edge_box)
        self.feather_slider.setRange(0, 40)  # 0.0 .. 20.0 px in 0.5 px steps
        self.feather_slider.setValue(0)
        self.feather_slider.valueChanged.connect(self._on_edge_control_changed)
        edge_form.addRow("Feather:", self.feather_label)
        edge_form.addRow(self.feather_slider)

        self.choke_label = QLabel("0.0 px", edge_box)
        self.choke_slider = QSlider(Qt.Orientation.Horizontal, edge_box)
        self.choke_slider.setRange(-20, 20)  # -10.0 .. +10.0 px in 0.5 px steps
        self.choke_slider.setValue(0)
        self.choke_slider.valueChanged.connect(self._on_edge_control_changed)
        edge_form.addRow("Choke:", self.choke_label)
        edge_form.addRow(self.choke_slider)

        self.gamma_label = QLabel("1.00", edge_box)
        self.gamma_slider = QSlider(Qt.Orientation.Horizontal, edge_box)
        self.gamma_slider.setRange(25, 400)  # 0.25 .. 4.00
        self.gamma_slider.setValue(100)
        self.gamma_slider.valueChanged.connect(self._on_edge_control_changed)
        edge_form.addRow("Gamma:", self.gamma_label)
        edge_form.addRow(self.gamma_slider)

        self.defringe_check = QCheckBox("De-fringe Preview", edge_box)
        self.defringe_check.setToolTip(
            "Estimate clean foreground colors in Checkerboard / Green BG modes (CPU-only)."
        )
        self.defringe_check.stateChanged.connect(self._on_edge_control_changed)
        edge_form.addRow(self.defringe_check)

        self.reset_edge_btn = QPushButton("Reset Edge Finishing", edge_box)
        self.reset_edge_btn.clicked.connect(self.reset_edge_settings)
        edge_form.addRow(self.reset_edge_btn)

        content_layout.addWidget(edge_box)
        content_layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll, stretch=1)

        self.warning_texts: list[str] = []
        self.clear()

    def clear(self) -> None:
        for lbl in self._fields.values():
            lbl.setText("—")
        self._set_warnings([])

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
        fps_str = f"{avg_fps} (VFR, r={r_fps})" if vfr else r_fps
        self._fields["fps"].setText(fps_str)

        frames = int(info.get("frame_count", 0))
        dur = float(info.get("duration_s", 0.0))
        self._fields["frames"].setText(f"{frames} ({dur:.2f} s)")

        pix = str(info.get("pix_fmt", "unknown"))
        depth = int(info.get("bit_depth", 8))
        self._fields["pix_fmt"].setText(f"{pix} ({depth}-bit)")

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
            ok_lbl = QLabel("No media warnings.", self._warnings_container)
            ok_lbl.setStyleSheet("color: #b8bec6;")
            ok_lbl.setMinimumHeight(20)
            self._warnings_layout.addWidget(ok_lbl)
            return

        for msg in messages:
            badge = QLabel(f"⚠ {msg}", self._warnings_container)
            badge.setWordWrap(True)
            badge.setStyleSheet(
                "background-color: #3a2e18; color: #f6d38b; "
                "border: 1px solid #8a6a2b; border-radius: 4px; padding: 4px 6px;"
            )
            self._warnings_layout.addWidget(badge)

    def edge_settings(self) -> EdgeSettings:
        """Return the current non-destructive edge-finishing settings."""
        return EdgeSettings(
            feather_px=self.feather_slider.value() * 0.5,
            choke_px=self.choke_slider.value() * 0.5,
            matte_gamma=self.gamma_slider.value() / 100.0,
            defringe_enabled=self.defringe_check.isChecked(),
        )

    def set_edge_settings(self, settings: EdgeSettings, *, emit: bool = True) -> None:
        """Apply ``settings`` to the Edge Finishing controls."""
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
        self._update_edge_labels()
        if emit:
            self.edge_settings_changed.emit(self.edge_settings())

    def reset_edge_settings(self) -> None:
        self.set_edge_settings(EdgeSettings(), emit=True)

    def _update_edge_labels(self) -> None:
        es = self.edge_settings()
        self.feather_label.setText(f"{es.feather_px:.1f} px")
        self.choke_label.setText(f"{es.choke_px:+.1f} px")
        self.gamma_label.setText(f"{es.matte_gamma:.2f}")

    def _on_edge_control_changed(self) -> None:
        self._update_edge_labels()
        self.edge_settings_changed.emit(self.edge_settings())
