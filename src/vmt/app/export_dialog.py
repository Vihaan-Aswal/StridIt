"""Export configuration dialog with size/space preflight and overwrite check.

Satisfies M2-06, M2-07, FR-E01..FR-E07, P-04, T-D05, T-D07.
"""

from __future__ import annotations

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
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from vmt.app.ui.dialogs_base import StyledDialog, show_confirm, show_warning
from vmt.app.ui.primitives import install_wheel_guard, make_mono_font
from vmt.core.errors import DiskFullError
from vmt.pipeline.compositing import AlphaMode, LayerScope
from vmt.pipeline.presets import (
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
    """Modal dialog for configuring matte or video-with-matte exports."""

    def __init__(
        self,
        source_info: dict[str, Any],
        *,
        in_frame: int | None = None,
        out_frame: int | None = None,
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
        self.setWindowTitle("Export Matte")
        self.setMinimumWidth(520)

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
        form = QFormLayout()

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("Matte only", "matte")
        self.mode_combo.addItem("Video with matte (Composite)", "composite")
        self.mode_combo.addItem("Video with alpha (ProRes 4444)", "alpha_video")
        form.addRow("Output mode:", self.mode_combo)

        self.quality_combo = QComboBox(self)
        self.quality_combo.addItem("Final Quality (Soft Matte)", "final")
        self.quality_combo.addItem("Draft Quality (Fast Binary)", "draft")
        self.quality_combo.setCurrentIndex(1 if default_quality == "draft" else 0)
        form.addRow("Mask quality:", self.quality_combo)

        self.preset_combo = QComboBox(self)
        default_idx = 0
        for idx, spec in enumerate(MATTE_PRESETS.values()):
            self.preset_combo.addItem(spec.label, spec.preset_id)
            if spec.preset_id == default_preset:
                default_idx = idx
        self.preset_combo.setCurrentIndex(default_idx)
        form.addRow("Matte preset:", self.preset_combo)

        self.preset_desc_label = QLabel("", self)
        self.preset_desc_label.setWordWrap(True)
        self.preset_desc_label.setStyleSheet("color: #b0b5be;")
        form.addRow("", self.preset_desc_label)

        self.alpha_mode_combo = QComboBox(self)
        self.alpha_mode_combo.addItem("Premultiplied (DaVinci Resolve default)", "premultiplied")
        self.alpha_mode_combo.addItem("Straight (Un-multiplied)", "straight")
        form.addRow("Alpha mode:", self.alpha_mode_combo)

        self.defringe_check = QCheckBox("Foreground Color Decontamination (De-fringe)", self)
        self.defringe_check.setChecked(bool(default_defringe))
        self.defringe_check.setToolTip(
            "Removes background halo/color bleed on semi-transparent hair and edges (CPU-only)."
        )
        form.addRow("Color cleanup:", self.defringe_check)

        self.queue_mode_combo = QComboBox(self)
        self.queue_mode_combo.addItem("Matte + Export", "matte_and_export")
        self.queue_mode_combo.addItem("Export Only", "export_only")
        queue_default_idx = self.queue_mode_combo.findData(
            "export_only" if has_mattes else "matte_and_export"
        )
        if queue_default_idx >= 0:
            self.queue_mode_combo.setCurrentIndex(queue_default_idx)
        form.addRow("Queue mode:", self.queue_mode_combo)

        self.layer_scope_combo = QComboBox(self)
        self.layer_scope_combo.addItem("Active Layer", "active")
        self.layer_scope_combo.addItem("Combined (Visible)", "combined")
        self.layer_scope_combo.addItem("Separate per Visible Layer", "separate")
        scope_default_idx = self.layer_scope_combo.findData(default_layer_scope)
        if scope_default_idx >= 0:
            self.layer_scope_combo.setCurrentIndex(scope_default_idx)
        form.addRow("Layers:", self.layer_scope_combo)

        self.refine_all_layers_btn = QPushButton("Refine All Layers", self)
        self.refine_all_layers_btn.setToolTip(
            "Refine Final Quality mattes for all visible, unlocked layers"
        )
        self.refine_all_layers_btn.setEnabled(refine_all_layers_handler is not None)
        self.refine_all_layers_btn.clicked.connect(self._on_refine_all_layers)
        form.addRow("", self.refine_all_layers_btn)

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
        form.addRow("Frame range:", self.range_combo)

        dest_row = QHBoxLayout()
        base_dir = (
            default_dir if default_dir is not None else (self._source_path.parent / "exports")
        )
        init_name = default_output_name(self._source_path, self.selected_preset(), mode="matte")
        self.dest_edit = QLineEdit(str(base_dir / init_name), self)
        self.browse_btn = QPushButton("Browse...", self)
        self.browse_btn.clicked.connect(self._on_browse)
        dest_row.addWidget(self.dest_edit, stretch=1)
        dest_row.addWidget(self.browse_btn)
        form.addRow("Destination:", dest_row)

        layout.addLayout(form)

        self.estimate_label = QLabel("", self)
        layout.addWidget(self.estimate_label)

        self.space_banner = QLabel("", self)
        self.space_banner.setWordWrap(True)
        layout.addWidget(self.space_banner)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.add_to_queue_btn = QPushButton("Add to Queue...", self)
        queue_enabled = add_to_queue_handler is not None and project_path is not None
        self.add_to_queue_btn.setEnabled(queue_enabled)
        if not queue_enabled:
            self.add_to_queue_btn.setToolTip(
                "Save the project first to enable adding this export to the render queue."
            )
        self.add_to_queue_btn.clicked.connect(self._on_add_to_queue)
        btn_row.addWidget(self.add_to_queue_btn)
        self.cancel_btn = QPushButton("Cancel", self)
        self.cancel_btn.clicked.connect(self.reject)
        self.export_btn = QPushButton("Export", self)
        self.export_btn.setDefault(True)
        self.export_btn.clicked.connect(self.try_accept)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.export_btn)
        layout.addLayout(btn_row)

        self.setMinimumWidth(560)
        self.export_btn.setProperty("variant", "primary")
        self.estimate_label.setFont(make_mono_font(9))
        install_wheel_guard(
            self.mode_combo,
            self.preset_combo,
            self.quality_combo,
            self.alpha_mode_combo,
            self.queue_mode_combo,
            self.layer_scope_combo,
            self.range_combo,
        )
        if not queue_enabled:
            self.queue_mode_combo.setVisible(False)
            lbl = form.labelForField(self.queue_mode_combo)
            if lbl is not None:
                lbl.setVisible(False)

        if not has_mattes and refine_all_layers_handler is not None:
            self.refine_all_layers_btn.setProperty("stale", True)
        elif refine_all_layers_handler is None:
            self.refine_all_layers_btn.setVisible(False)
        self.dest_edit.setCursorPosition(0)

        self.mode_combo.currentIndexChanged.connect(self._on_format_changed)
        self.preset_combo.currentIndexChanged.connect(self._on_format_changed)
        self.range_combo.currentIndexChanged.connect(self._refresh_estimates)
        self.layer_scope_combo.currentIndexChanged.connect(self._refresh_estimates)
        self.dest_edit.textChanged.connect(self._refresh_estimates)

        self._on_format_changed()

    def selected_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def selected_quality(self) -> str:
        return str(self.quality_combo.currentData())

    def selected_preset(self) -> str:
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
        mode = self.selected_mode()
        self.preset_combo.setEnabled(mode == "matte")
        if mode == "matte":
            self.preset_desc_label.setText(MATTE_PRESETS[self.selected_preset()].description)
        elif mode == "composite":
            self.preset_desc_label.setText(
                "H.264 composite over solid color with source audio stream-copied."
            )
        else:
            self.preset_desc_label.setText(
                "ProRes 4444 RGBA with embedded alpha and source audio stream-copied."
            )

        preset = self.selected_preset()
        if mode == "matte" and preset == "exr_rgba_sequence":
            # EXR stores associated alpha (ffmpeg premultiplies on encode):
            # default to Premultiplied on every entry to this preset, but let
            # the user toggle to Straight afterwards.
            premult_idx = self.alpha_mode_combo.findData("premultiplied")
            if premult_idx >= 0:
                self.alpha_mode_combo.setCurrentIndex(premult_idx)
            self.alpha_mode_combo.setEnabled(True)
            self.defringe_check.setEnabled(True)
        elif mode == "matte" and preset in _GRAYSCALE_MATTE_PRESETS:
            # Grayscale matte presets have no RGB alpha mode or foreground to decontaminate.
            self.alpha_mode_combo.setEnabled(False)
            self.defringe_check.setEnabled(False)
        else:
            self.alpha_mode_combo.setEnabled(True)
            self.defringe_check.setEnabled(True)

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

        dest_path = Path(self.dest_edit.text().strip() or ".")
        try:
            space = check_free_space(
                dest_path.parent, total_bytes, reserve_bytes=self._reserve_bytes
            )
        except DiskFullError as exc:
            self.space_banner.setText(f"⚠ {exc.detail}")
            self.space_banner.setStyleSheet(
                "background-color: #4a1e1e; color: #ffb4b4; "
                "border: 1px solid #a83838; border-radius: 4px; padding: 6px;"
            )
            self.export_btn.setEnabled(False)
            return
        except Exception as exc:
            self.space_banner.setText(f"⚠ {exc}")
            self.space_banner.setStyleSheet("color: #f6d38b;")
            self.export_btn.setEnabled(False)
            return

        self.export_btn.setEnabled(True)
        if space.warning:
            self.space_banner.setText(f"⚠ {space.warning}")
            self.space_banner.setStyleSheet(
                "background-color: #3a2e18; color: #f6d38b; "
                "border: 1px solid #8a6a2b; border-radius: 4px; padding: 6px;"
            )
        else:
            self.space_banner.setText(f"Free space: {_format_size(space.free_bytes)}")
            self.space_banner.setStyleSheet("color: #9aa0a6;")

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
                self.last_error = "Destination cannot overwrite the source video (FR-M04)."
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
