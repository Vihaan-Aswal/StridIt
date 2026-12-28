"""Export configuration dialog with size/space preflight and overwrite check.

Satisfies M2-06, M2-07, FR-E01..FR-E07, P-04, T-D05, T-D07.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from stridit.app.ui.dialogs_base import (
    DialogFooter,
    DialogHeader,
    StyledDialog,
    show_confirm,
    show_warning,
)
from stridit.app.ui.primitives import (
    SectionDivider,
    SectionHeader,
    SegmentedControl,
    install_wheel_guard,
    make_mono_font,
)
from stridit.app.ui.tokens import (
    BG_CANVAS,
    BG_ELEVATED,
    BORDER_SUBTLE,
    RADIUS_MD,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)
from stridit.core.errors import DiskFullError
from stridit.pipeline.compositing import AlphaMode, LayerScope
from stridit.pipeline.presets import (
    DEFAULT_RESERVE_BYTES,
    MATTE_PRESETS,
    check_free_space,
    default_output_name,
    estimate_export,
)


@dataclass(frozen=True)
class ExportRequest:
    """Validated export parameters produced by ``ExportDialog``."""

    mode: str
    preset: str
    dest: Path
    start_frame: int
    frame_count: int
    overwrite: bool = False
    reserve_bytes: int = DEFAULT_RESERVE_BYTES
    quality: str = "final"
    matting_budget_mp: float = 0.42
    alpha_mode: AlphaMode = "premultiplied"
    defringe_enabled: bool = False
    layer_scope: LayerScope = "active"
    target_obj_ids: tuple[int, ...] = ()
    active_obj_id: int = 0  # 0 = resolve from MainWindow._active_obj_id at export


def _parse_fps(info: dict[str, Any]) -> float:
    for key in ("avg_frame_rate", "r_frame_rate"):
        raw = info.get(key)
        if isinstance(raw, str) and raw not in {"", "0/0", "N/A"}:
            try:
                val = float(Fraction(raw))
                if val > 0.0:
                    return val
            except (ValueError, ZeroDivisionError):
                pass
    return 24.0


def _format_size(nbytes: int) -> str:
    gb = nbytes / float(1024**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = nbytes / float(1024**2)
    if mb >= 1.0:
        return f"{mb:.1f} MB"
    return f"{max(1, nbytes // 1024)} KB"


_GRAYSCALE_MATTE_PRESETS = frozenset(
    {
        "prores422hq_gray",
        "png_sequence",
        "exr_sequence",
        "ffv1_gray",
    }
)


class ExportDialog(StyledDialog):
    """Modal dialog for configuring video, transparent video, or matte exports."""

    def __init__(
        self,
        source_info: dict[str, Any],
        *,
        in_frame: int | None = None,
        out_frame: int | None = None,
        default_mode: str = "composite",
        default_preset: str = "prores422hq_gray",
        default_quality: str = "final",
        default_budget_mp: float = 0.42,
        default_defringe: bool = False,
        default_dir: Path | None = None,
        reserve_bytes: int = DEFAULT_RESERVE_BYTES,
        confirm_overwrite: Callable[[Path], bool] | None = None,
        parent: QWidget | None = None,
        project_path: Path | str | None = None,
        has_mattes: bool = False,
        add_to_queue_handler: Callable[[dict[str, Any]], bool] | None = None,
        default_layer_scope: LayerScope = "active",
        active_obj_id: int = 0,
        visible_obj_ids: tuple[int, ...] = (),
        refine_all_layers_handler: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export")
        self.setMinimumWidth(560)

        self._source_info = source_info
        self._source_path = Path(str(source_info.get("path", "source.mp4")))
        self._display_w = int(source_info.get("display_w", 1920))
        self._display_h = int(source_info.get("display_h", 1080))
        self._total_frames = max(1, int(source_info.get("frame_count", 1)))
        self._fps = _parse_fps(source_info)
        self._reserve_bytes = reserve_bytes
        self._confirm_overwrite = confirm_overwrite
        self._queue_project_path = Path(project_path) if project_path is not None else None
        self._add_to_queue_handler = add_to_queue_handler
        self._active_obj_id = int(active_obj_id)
        self._visible_obj_ids = tuple(visible_obj_ids)
        self._refine_all_layers_handler = refine_all_layers_handler
        self.refine_all_requested: bool = False
        self._default_budget_mp = float(default_budget_mp)
        self.request: ExportRequest | None = None
        self.last_error: str | None = None

        self._in_frame = in_frame
        self._out_frame = out_frame

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        fps_str = (
            f"{round(self._fps)} fps"
            if abs(self._fps - round(self._fps)) < 1e-3
            else f"{self._fps:.2f} fps"
        )
        has_audio = bool(source_info.get("audio"))
        audio_suffix = " · Audio preserved" if has_audio else ""
        layout.addWidget(
            DialogHeader(
                "Export",
                subtitle=(
                    f"{self._source_path.name} · {self._display_w}×{self._display_h} · "
                    f"{fps_str} · {self._total_frames} frames{audio_suffix}"
                ),
                icon_name="export",
                parent=self,
            )
        )

        # Primary (Beginner-First) Section
        self._fmt_form = QFormLayout()
        self._fmt_form.setContentsMargins(0, 0, 0, 0)
        self._fmt_form.setSpacing(8)

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("Video (Matches Source)", "composite")
        self.mode_combo.addItem("Transparent Video (ProRes 4444)", "alpha_video")
        self.mode_combo.addItem("Matte Only", "matte")
        init_mode_idx = self.mode_combo.findData(default_mode)
        self.mode_combo.setCurrentIndex(init_mode_idx if init_mode_idx >= 0 else 0)
        self.mode_combo.setVisible(False)
        initial_mode = str(self.mode_combo.currentData())

        self.mode_segmented = SegmentedControl(
            [
                ("composite", "Video"),
                ("alpha_video", "Transparent Video"),
                ("matte", "Matte Only"),
            ],
            default_key=initial_mode,
            button_height=26,
            accent_active=True,
            parent=self,
        )
        self.mode_segmented.changed.connect(self._on_mode_segmented_changed)
        self._fmt_form.addRow("Output:", self.mode_segmented)

        self.preset_combo = QComboBox(self)
        default_idx = 0
        for idx, spec in enumerate(MATTE_PRESETS.values()):
            self.preset_combo.addItem(spec.label, spec.preset_id)
            if spec.preset_id == default_preset:
                default_idx = idx
        self.preset_combo.setCurrentIndex(default_idx)
        self.preset_combo.setToolTip(
            "Choose the output container or image sequence format for your editor."
        )
        self._fmt_form.addRow("Format:", self.preset_combo)

        self.preset_desc_label = QLabel("", self)
        self.preset_desc_label.setWordWrap(True)
        self.preset_desc_label.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
        self._fmt_form.addRow("", self.preset_desc_label)

        self.range_combo = QComboBox(self)
        self.range_combo.addItem(f"Full clip (0–{self._total_frames - 1})", "full")
        if in_frame is not None or out_frame is not None:
            lo = 0 if in_frame is None else max(0, min(in_frame, self._total_frames - 1))
            hi = (
                self._total_frames - 1
                if out_frame is None
                else max(0, min(out_frame, self._total_frames - 1))
            )
            if lo > hi:
                lo, hi = hi, lo
            self.range_combo.addItem(f"In/Out range ({lo}–{hi})", "range")
            self.range_combo.setCurrentIndex(1)
        self.range_combo.setToolTip("Export the full clip or only the active In/Out range.")
        self._fmt_form.addRow("Frame range:", self.range_combo)
        self._fmt_form.setRowVisible(self.range_combo, self.range_combo.count() > 1)

        dest_row = QHBoxLayout()
        base_dir = (
            default_dir if default_dir is not None else (self._source_path.parent / "exports")
        )
        init_name = default_output_name(
            self._source_path, self.selected_preset(), mode=initial_mode
        )
        self.dest_edit = QLineEdit(str(base_dir / init_name), self)
        self.browse_btn = QPushButton("Browse…", self)
        self.browse_btn.clicked.connect(self._on_browse)
        dest_row.addWidget(self.dest_edit, stretch=1)
        dest_row.addWidget(self.browse_btn)
        self._fmt_form.addRow("Save to:", dest_row)
        layout.addLayout(self._fmt_form)

        # Inline unmatted callout (shown only when frames are unmatted and handler exists)
        self.refine_all_layers_btn = QPushButton("Refine All Layers", self)
        self.refine_all_layers_btn.setToolTip(
            "Refine Final Quality mattes for all visible, unlocked layers"
        )
        self.refine_all_layers_btn.setEnabled(refine_all_layers_handler is not None)
        self.refine_all_layers_btn.clicked.connect(self._on_refine_all_layers)
        if refine_all_layers_handler is not None and not has_mattes:
            callout = QFrame(self)
            callout.setObjectName("exportRefineCallout")
            callout.setStyleSheet(
                f"QFrame#exportRefineCallout {{ background-color: {BG_ELEVATED}; "
                f"border: 1px solid {BORDER_SUBTLE}; border-radius: {RADIUS_MD}px; }}"
            )
            c_row = QHBoxLayout(callout)
            c_row.setContentsMargins(10, 6, 10, 6)
            c_row.setSpacing(8)
            c_lbl = QLabel(
                "Some frames are unmatted — refine before exporting for soft hair edges.",
                callout,
            )
            c_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
            c_lbl.setWordWrap(True)
            c_row.addWidget(c_lbl, stretch=1)
            self.refine_all_layers_btn.setProperty("stale", True)
            c_row.addWidget(self.refine_all_layers_btn)
            layout.addWidget(callout)
        else:
            self.refine_all_layers_btn.setVisible(False)

        # Collapsible Advanced Options (Veteran Controls)
        layout.addWidget(SectionDivider("Options", top_hairline=True, parent=self))
        self.advanced_header = SectionHeader("Advanced Options", collapsed=True, parent=self)
        self.advanced_container = QWidget(self)
        self._adv_form = QFormLayout(self.advanced_container)
        self._adv_form.setContentsMargins(0, 4, 0, 2)
        self._adv_form.setSpacing(8)

        self.alpha_format_combo = QComboBox(self)
        self.alpha_format_combo.addItem("ProRes 4444 (10-bit RGBA .mov)", "alpha_video")
        self.alpha_format_combo.addItem(
            "OpenEXR Sequence (32-bit Float Linear RGBA)", "exr_rgba_sequence"
        )
        self.alpha_format_combo.setToolTip(
            "ProRes 4444 is best for NLE timelines; OpenEXR is best for VFX/Nuke/Fusion."
        )
        self._adv_form.addRow("RGBA format:", self.alpha_format_combo)

        self.quality_combo = QComboBox(self)
        self.quality_combo.addItem("Soft Matte (Final Quality)", "final")
        self.quality_combo.addItem("Fast Binary (Draft)", "draft")
        self.quality_combo.setCurrentIndex(1 if default_quality == "draft" else 0)
        self.quality_combo.setToolTip(
            "Soft Matte preserves smooth hair and semi-transparent edges; "
            "Fast Binary exports crisp tracking masks quickly."
        )
        self._adv_form.addRow("Mask quality:", self.quality_combo)

        self.alpha_mode_combo = QComboBox(self)
        self.alpha_mode_combo.addItem("Premultiplied (DaVinci Resolve default)", "premultiplied")
        self.alpha_mode_combo.addItem("Straight (Un-multiplied)", "straight")
        self.alpha_mode_combo.setToolTip(
            "Premultiplied is recommended for DaVinci Resolve / Fusion. "
            "Straight is recommended for After Effects / Premiere."
        )
        self._adv_form.addRow("Alpha mode:", self.alpha_mode_combo)

        self.defringe_check = QCheckBox("Remove edge color spill (De-fringe)", self)
        self.defringe_check.setChecked(bool(default_defringe))
        self.defringe_check.setToolTip(
            "Removes background halo/color bleed on semi-transparent hair and edges (CPU-only)."
        )
        self._adv_form.addRow("Color cleanup:", self.defringe_check)

        self.layer_scope_combo = QComboBox(self)
        self.layer_scope_combo.addItem("Active Layer", "active")
        self.layer_scope_combo.addItem("Combined (Visible)", "combined")
        self.layer_scope_combo.addItem("Separate per Visible Layer", "separate")
        scope_default_idx = self.layer_scope_combo.findData(default_layer_scope)
        if scope_default_idx >= 0:
            self.layer_scope_combo.setCurrentIndex(scope_default_idx)
        self.layer_scope_combo.setToolTip(
            "Export only the active layer, combine all visible layers into one matte, "
            "or render each visible layer as its own file."
        )
        self._adv_form.addRow("Layers:", self.layer_scope_combo)

        self.queue_mode_combo = QComboBox(self)
        self.queue_mode_combo.addItem("Matte + Export", "matte_and_export")
        self.queue_mode_combo.addItem("Export Only", "export_only")
        queue_default_idx = self.queue_mode_combo.findData(
            "export_only" if has_mattes else "matte_and_export"
        )
        if queue_default_idx >= 0:
            self.queue_mode_combo.setCurrentIndex(queue_default_idx)
        self.queue_mode_combo.setToolTip(
            "Matte + Export runs soft-alpha refinement before exporting in the Render Queue. "
            "Export Only uses existing masks/mattes."
        )
        self._adv_form.addRow("Queue mode:", self.queue_mode_combo)

        self.advanced_container.setVisible(False)
        self.advanced_header.toggled.connect(self._on_advanced_toggled)
        layout.addWidget(self.advanced_header)
        layout.addWidget(self.advanced_container)

        # Estimate Summary Bar
        est_frame = QFrame(self)
        est_frame.setObjectName("exportEstimateBar")
        est_frame.setStyleSheet(
            f"QFrame#exportEstimateBar {{ background-color: {BG_CANVAS}; "
            f"border: 1px solid {BORDER_SUBTLE}; border-radius: {RADIUS_MD}px; }}"
        )
        est_layout = QVBoxLayout(est_frame)
        est_layout.setContentsMargins(10, 8, 10, 8)
        est_layout.setSpacing(4)

        self.estimate_label = QLabel("", est_frame)
        self.estimate_label.setFont(make_mono_font(8))
        self.estimate_label.setStyleSheet(f"color: {TEXT_PRIMARY};")
        est_layout.addWidget(self.estimate_label)

        self.space_banner = QLabel("", est_frame)
        self.space_banner.setWordWrap(True)
        est_layout.addWidget(self.space_banner)
        layout.addWidget(est_frame)

        # Footer
        self.add_to_queue_btn = QPushButton("Add to Queue…", self)
        queue_enabled = add_to_queue_handler is not None and project_path is not None
        self.add_to_queue_btn.setEnabled(queue_enabled)
        self.add_to_queue_btn.setVisible(queue_enabled)
        self.add_to_queue_btn.clicked.connect(self._on_add_to_queue)

        self.footer = DialogFooter(
            confirm_text="Export",
            cancel_text="Cancel",
            primary=True,
            left_widgets=[self.add_to_queue_btn],
            parent=self,
        )
        self.export_btn = self.footer.confirm_btn
        assert self.footer.cancel_btn is not None
        self.cancel_btn = self.footer.cancel_btn
        self.footer.confirmed.connect(self.try_accept)
        self.footer.cancelled.connect(self.reject)
        layout.addWidget(self.footer)

        install_wheel_guard(
            self.mode_combo,
            self.preset_combo,
            self.alpha_format_combo,
            self.quality_combo,
            self.alpha_mode_combo,
            self.queue_mode_combo,
            self.layer_scope_combo,
            self.range_combo,
        )
        self._adv_form.setRowVisible(self.queue_mode_combo, queue_enabled)

        self.dest_edit.setCursorPosition(0)

        self.mode_combo.currentIndexChanged.connect(self._on_format_changed)
        self.preset_combo.currentIndexChanged.connect(self._on_format_changed)
        self.alpha_format_combo.currentIndexChanged.connect(self._on_format_changed)
        self.range_combo.currentIndexChanged.connect(self._refresh_estimates)
        self.layer_scope_combo.currentIndexChanged.connect(self._refresh_estimates)
        self.dest_edit.textChanged.connect(self._refresh_estimates)

        self.setTabOrder(self.preset_combo, self.range_combo)
        self.setTabOrder(self.range_combo, self.dest_edit)
        self.setTabOrder(self.dest_edit, self.browse_btn)
        self.setTabOrder(self.browse_btn, self.export_btn)
        self.setTabOrder(self.export_btn, self.cancel_btn)
        self._on_format_changed()

    def _on_advanced_toggled(self, expanded: bool) -> None:
        self.advanced_container.setVisible(expanded)
        self.adjustSize()

    def _on_mode_segmented_changed(self, mode_key: str) -> None:
        idx = self.mode_combo.findData(mode_key)
        if idx >= 0 and self.mode_combo.currentIndex() != idx:
            self.mode_combo.setCurrentIndex(idx)

    def _ui_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def selected_mode(self) -> str:
        ui_mode = self._ui_mode()
        if (
            ui_mode == "alpha_video"
            and self.alpha_format_combo.currentData() == "exr_rgba_sequence"
        ):
            return "matte"
        return ui_mode

    def selected_quality(self) -> str:
        return str(self.quality_combo.currentData())

    def selected_preset(self) -> str:
        if (
            self._ui_mode() == "alpha_video"
            and self.alpha_format_combo.currentData() == "exr_rgba_sequence"
        ):
            return "exr_rgba_sequence"
        return str(self.preset_combo.currentData())

    def selected_range(self) -> tuple[int, int]:
        if self.range_combo.currentData() == "range":
            lo = (
                0 if self._in_frame is None else max(0, min(self._in_frame, self._total_frames - 1))
            )
            hi = (
                self._total_frames - 1
                if self._out_frame is None
                else max(0, min(self._out_frame, self._total_frames - 1))
            )
            if lo > hi:
                lo, hi = hi, lo
            return lo, hi - lo + 1
        return 0, self._total_frames

    def _on_format_changed(self) -> None:
        ui_mode = self._ui_mode()
        mode = self.selected_mode()
        preset = self.selected_preset()
        self.mode_segmented.set_current(ui_mode, emit=False)
        self.preset_combo.setEnabled(ui_mode == "matte")
        self._fmt_form.setRowVisible(self.preset_combo, ui_mode == "matte")
        self._adv_form.setRowVisible(self.alpha_format_combo, ui_mode == "alpha_video")
        if ui_mode == "matte" or (ui_mode == "alpha_video" and preset == "exr_rgba_sequence"):
            self.preset_desc_label.setText(MATTE_PRESETS[preset].description)
        elif ui_mode == "composite":
            self.preset_desc_label.setText(
                "Matches source resolution, frame rate, color, and audio at maximum quality (.mp4)."
            )
        else:
            self.preset_desc_label.setText(
                "ProRes 4444 with transparent background and original audio (.mov)."
            )

        if mode == "matte" and preset == "exr_rgba_sequence":
            # EXR stores associated alpha (ffmpeg premultiplies on encode):
            # default to Premultiplied on every entry to this preset, but let
            # the user toggle to Straight afterwards.
            premult_idx = self.alpha_mode_combo.findData("premultiplied")
            if premult_idx >= 0:
                self.alpha_mode_combo.setCurrentIndex(premult_idx)

        alpha_ok = (mode == "alpha_video") or (
            mode == "matte" and preset not in _GRAYSCALE_MATTE_PRESETS
        )
        defringe_ok = (mode != "matte") or (preset not in _GRAYSCALE_MATTE_PRESETS)

        self.alpha_mode_combo.setEnabled(alpha_ok)
        self._adv_form.setRowVisible(self.alpha_mode_combo, alpha_ok)
        self.defringe_check.setEnabled(defringe_ok)
        self._adv_form.setRowVisible(self.defringe_check, defringe_ok)

        cur_dest = Path(self.dest_edit.text().strip() or ".")
        parent = (
            cur_dest.parent if str(cur_dest.parent) != "." else self._source_path.parent / "exports"
        )
        new_name = default_output_name(self._source_path, self.selected_preset(), mode=mode)
        self.dest_edit.setText(str(parent / new_name))
        self.dest_edit.setCursorPosition(0)
        self._refresh_estimates()

    def _on_browse(self) -> None:
        cur = Path(self.dest_edit.text().strip())
        mode = self.selected_mode()
        preset = self.selected_preset()
        if mode == "matte" and MATTE_PRESETS[preset].is_sequence:
            chosen_dir = QFileDialog.getExistingDirectory(
                self, "Choose Destination Folder", str(cur.parent)
            )
            if chosen_dir:
                name = default_output_name(self._source_path, preset, mode="matte")
                self.dest_edit.setText(str(Path(chosen_dir) / name))
            return

        selected, _ = QFileDialog.getSaveFileName(self, "Export Destination", str(cur))
        if selected:
            self.dest_edit.setText(selected)

    def _refresh_estimates(self) -> None:
        self.dest_edit.setToolTip(self.dest_edit.text())
        mode = self.selected_mode()
        preset = self.selected_preset()
        _, count = self.selected_range()
        est = estimate_export(
            preset,
            self._display_w,
            self._display_h,
            count,
            fps=self._fps,
            mode=mode,
        )
        layer_mult = (
            max(1, len(self._visible_obj_ids)) if self.selected_layer_scope() == "separate" else 1
        )
        total_bytes = est.bytes_est * layer_mult
        total_seconds = est.seconds_est * layer_mult
        layer_note = f" · {layer_mult} layers" if layer_mult > 1 else ""
        self.estimate_label.setText(
            f"Estimated size: {_format_size(total_bytes)} · "
            f"Estimated time: ~{total_seconds:.1f} s ({count} frames{layer_note})"
        )

        def _set_space_callout(variant: str) -> None:
            self.space_banner.setProperty("callout", variant)
            if variant:
                self.space_banner.setStyleSheet("")
            else:
                self.space_banner.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 11px;")
            self.space_banner.style().unpolish(self.space_banner)
            self.space_banner.style().polish(self.space_banner)

        dest_path = Path(self.dest_edit.text().strip() or ".")
        try:
            space = check_free_space(
                dest_path.parent, total_bytes, reserve_bytes=self._reserve_bytes
            )
        except DiskFullError as exc:
            self.space_banner.setText(f"⚠ {exc.detail}")
            _set_space_callout("danger")
            self.export_btn.setEnabled(False)
            return
        except Exception as exc:
            logging.getLogger(__name__).warning("Export space estimate failed: %s", exc)
            self.space_banner.setText(
                "⚠ Could not estimate disk space for this destination. Check folder permissions."
            )
            _set_space_callout("warning")
            self.export_btn.setEnabled(False)
            return

        self.export_btn.setEnabled(True)
        if space.warning:
            self.space_banner.setText(f"⚠ {space.warning}")
            _set_space_callout("warning")
        else:
            self.space_banner.setText(f"Free space: {_format_size(space.free_bytes)}")
            _set_space_callout("")

    def selected_queue_mode(self) -> str:
        return str(self.queue_mode_combo.currentData())

    def selected_layer_scope(self) -> LayerScope:
        raw = str(self.layer_scope_combo.currentData())
        return raw if raw in ("active", "combined", "separate") else "active"  # type: ignore[return-value]

    def target_obj_ids(self) -> tuple[int, ...]:
        if self.selected_layer_scope() == "active":
            return ()
        return self._visible_obj_ids

    def _on_refine_all_layers(self) -> None:
        if self._refine_all_layers_handler is None:
            return
        self.refine_all_requested = True
        self._refine_all_layers_handler()

    def _on_add_to_queue(self) -> None:
        if self._add_to_queue_handler is None or self._queue_project_path is None:
            return
        dest = Path(self.dest_edit.text().strip() or ".")
        raw_am = str(self.alpha_mode_combo.currentData())
        alpha_mode: AlphaMode = "straight" if raw_am == "straight" else "premultiplied"
        params: dict[str, Any] = {
            "preset_id": self.selected_preset(),
            "alpha_mode": alpha_mode,
            "defringe_enabled": self.defringe_check.isChecked(),
            "output_dir": str(dest.parent),
            "mode": self.selected_queue_mode(),
            "export_mode": self.selected_mode(),
            "label": self._queue_project_path.stem,
            "project_path": str(self._queue_project_path),
            "layer_scope": self.selected_layer_scope(),
            "target_obj_ids": list(self.target_obj_ids()),
        }
        if self._add_to_queue_handler(params):
            self.done(0)

    def try_accept(self) -> bool:
        """Validate destination, free space, and overwrite confirmation before accepting."""
        self.last_error = None
        dest = Path(self.dest_edit.text().strip())
        try:
            if dest.resolve() == self._source_path.resolve():
                self.last_error = "Destination cannot overwrite the source video."
                show_warning(self, "Invalid Destination", self.last_error)
                return False
        except OSError:
            pass

        mode = self.selected_mode()
        preset = self.selected_preset()
        start_frame, count = self.selected_range()
        est = estimate_export(
            preset, self._display_w, self._display_h, count, fps=self._fps, mode=mode
        )
        layer_mult = (
            max(1, len(self.target_obj_ids())) if self.selected_layer_scope() == "separate" else 1
        )
        try:
            check_free_space(
                dest.parent, est.bytes_est * layer_mult, reserve_bytes=self._reserve_bytes
            )
        except DiskFullError as exc:
            self.last_error = exc.detail
            self._refresh_estimates()
            return False

        overwrite = False
        if dest.exists():
            if self._confirm_overwrite is not None:
                confirmed = self._confirm_overwrite(dest)
            else:
                confirmed = show_confirm(
                    self,
                    "Confirm Overwrite",
                    f"A file or folder named '{dest.name}' already exists. Replace it?",
                    confirm_text="Replace",
                    cancel_text="Cancel",
                    danger=True,
                )
            if not confirmed:
                self.last_error = f"Overwrite declined for '{dest.name}'."
                return False
            overwrite = True

        raw_am = str(self.alpha_mode_combo.currentData())
        alpha_mode: AlphaMode = "straight" if raw_am == "straight" else "premultiplied"
        self.request = ExportRequest(
            mode=mode,
            preset=preset,
            dest=dest,
            start_frame=start_frame,
            frame_count=count,
            overwrite=overwrite,
            reserve_bytes=self._reserve_bytes,
            quality=self.selected_quality(),
            matting_budget_mp=self._default_budget_mp,
            alpha_mode=alpha_mode,
            defringe_enabled=self.defringe_check.isChecked(),
            layer_scope=self.selected_layer_scope(),
            target_obj_ids=self.target_obj_ids(),
            active_obj_id=self._active_obj_id,
        )
        self.accept()
        return True
