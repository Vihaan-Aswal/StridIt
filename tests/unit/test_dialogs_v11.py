"""Unit tests for StridIt v1.1 Wave 3 dialog unification and bug fixes."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from stridit.app.export_dialog import ExportDialog
from stridit.app.first_run_dialog import FirstRunDialog
from stridit.app.model_manager_dialog import ModelManagerDialog
from stridit.app.shortcuts_dialog import SHORTCUT_ENTRIES, ShortcutsDialog
from stridit.core.config import AppConfig


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def test_export_dialog_disables_alpha_and_defringe_for_grayscale_presets(tmp_path: Path) -> None:
    _ensure_app()
    info = {
        "path": str(tmp_path / "clip.mp4"),
        "display_w": 1280,
        "display_h": 720,
        "frame_count": 24,
        "r_frame_rate": "24/1",
    }
    dlg = ExportDialog(
        info, default_mode="matte", default_dir=tmp_path / "exports", reserve_bytes=0
    )
    try:
        # Matte mode with prores422hq_gray (grayscale matte) -> disabled & hidden
        assert not dlg.alpha_mode_combo.isEnabled()
        assert dlg.alpha_mode_combo.isHidden()
        assert not dlg.defringe_check.isEnabled()
        assert dlg.defringe_check.isHidden()

        # Switch to exr_rgba_sequence -> enabled
        rgba_idx = dlg.preset_combo.findData("exr_rgba_sequence")
        assert rgba_idx >= 0
        dlg.preset_combo.setCurrentIndex(rgba_idx)
        assert dlg.alpha_mode_combo.isEnabled()
        assert dlg.defringe_check.isEnabled()
    finally:
        dlg.close()

    # Default composite mode hides alpha_mode_combo and enables defringe_check
    dlg_default = ExportDialog(info, default_dir=tmp_path / "exports", reserve_bytes=0)
    try:
        assert dlg_default.windowTitle() == "Export"
        assert dlg_default.selected_mode() == "composite"
        assert dlg_default.advanced_container.isHidden()
        assert dlg_default.preset_combo.isHidden()
        assert dlg_default.alpha_format_combo.isHidden()
        assert dlg_default.alpha_mode_combo.isHidden()
        assert dlg_default.defringe_check.isEnabled()
        assert dlg_default.add_to_queue_btn.isHidden()
        assert dlg_default.refine_all_layers_btn.isHidden()
        dlg_default.advanced_header.toggle()
        assert not dlg_default.advanced_container.isHidden()

        # Transparent Video exposes RGBA format picker (ProRes 4444 vs OpenEXR RGBA)
        alpha_btn = dlg_default.mode_segmented.button("alpha_video")
        assert alpha_btn is not None
        alpha_btn.click()
        assert not dlg_default.alpha_format_combo.isHidden()
        assert dlg_default.selected_mode() == "alpha_video"
        exr_idx = dlg_default.alpha_format_combo.findData("exr_rgba_sequence")
        assert exr_idx >= 0
        dlg_default.alpha_format_combo.setCurrentIndex(exr_idx)
        assert dlg_default.selected_mode() == "matte"
        assert dlg_default.selected_preset() == "exr_rgba_sequence"
        assert dlg_default.mode_segmented.current_key() == "alpha_video"
    finally:
        dlg_default.close()


def test_export_dialog_try_accept_multiplies_disk_check_by_layer_mult(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_app()
    info = {
        "path": str(tmp_path / "clip.mp4"),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
    }
    checked_bytes: list[int] = []

    class _SpaceOk:
        warning = False
        free_bytes = 10**12
        required_bytes = 0

    def _capture_check(path: Path, est_bytes: int, *, reserve_bytes: int = 0) -> _SpaceOk:
        checked_bytes.append(est_bytes)
        return _SpaceOk()

    monkeypatch.setattr("stridit.app.export_dialog.check_free_space", _capture_check)

    dlg = ExportDialog(
        info,
        default_dir=tmp_path / "exports",
        reserve_bytes=0,
        visible_obj_ids=(1, 2, 3),
        default_layer_scope="separate",
    )
    try:
        checked_bytes.clear()
        assert dlg.try_accept() is True
        assert len(checked_bytes) == 1
        sep_bytes = checked_bytes[0]
    finally:
        dlg.close()

    dlg_single = ExportDialog(
        info,
        default_dir=tmp_path / "exports",
        reserve_bytes=0,
        visible_obj_ids=(1, 2, 3),
        default_layer_scope="active",
    )
    try:
        checked_bytes.clear()
        assert dlg_single.try_accept() is True
        assert len(checked_bytes) == 1
        assert sep_bytes == checked_bytes[0] * 3
    finally:
        dlg_single.close()


def test_model_manager_close_cancels_and_no_locate_button() -> None:
    _ensure_app()
    dlg = ModelManagerDialog(
        config=AppConfig(),
        verify_on_open=False,
    )
    assert not hasattr(dlg, "locate_btn")

    # Verify closeEvent sets cancel event cleanly
    cancel_ev = threading.Event()
    dlg._cancel_event = cancel_ev
    dlg.close()
    assert cancel_ev.is_set()


def test_first_run_download_callback_and_shortcuts_live_filter() -> None:
    _ensure_app()
    called: list[bool] = []
    fr = FirstRunDialog(config=AppConfig(), on_download_models=lambda: called.append(True))
    fr._on_download_clicked()
    assert called == [True]
    fr.close()

    sd = ShortcutsDialog()
    assert sd.table.rowCount() == len(SHORTCUT_ENTRIES)
    sd.search_edit.setText("magenta")
    sd.search_edit.setText("Ctrl+R")
    assert 0 < sd.table.rowCount() < len(SHORTCUT_ENTRIES)
    sd.search_edit.setText("")
    assert sd.table.rowCount() == len(SHORTCUT_ENTRIES)
    sd.close()


def test_zero_stock_qmessagebox_calls_in_app() -> None:
    repo = Path(__file__).resolve().parents[2]
    app_root = repo / "src" / "stridit" / "app"
    hits: list[str] = []
    for py_file in sorted(app_root.rglob("*.py")):
        if py_file.name == "dialogs_base.py":
            continue
        text = py_file.read_text(encoding="utf-8")
        if "QMessageBox" in text:
            hits.append(str(py_file.relative_to(repo)))
    assert hits == [], f"Stock QMessageBox found in: {hits}"


def test_layer5_export_dialog_segmented_mode_and_tokens(tmp_path: Path) -> None:
    _ensure_app()
    info = {
        "path": str(tmp_path / "clip.mp4"),
        "display_w": 1920,
        "display_h": 1080,
        "frame_count": 48,
        "r_frame_rate": "24/1",
    }
    dlg = ExportDialog(
        info,
        default_dir=tmp_path / "exports",
        reserve_bytes=0,
        has_mattes=True,
        refine_all_layers_handler=lambda: None,
    )
    try:
        assert dlg.mode_segmented.current_key() == "composite"
        assert dlg.refine_all_layers_btn.isHidden()
        matte_btn = dlg.mode_segmented.button("matte")
        assert matte_btn is not None
        matte_btn.click()
        assert dlg.selected_mode() == "matte"
        assert not dlg.preset_combo.isHidden()
        assert "#4a1e1e" not in dlg.space_banner.styleSheet()
        assert "#b0b5be" not in dlg.preset_desc_label.styleSheet()
    finally:
        dlg.close()


def test_layer5_queue_dialog_stacked_empty_state_and_human_labels(tmp_path: Path) -> None:
    _ensure_app()
    from PySide6.QtWidgets import QLabel

    from stridit.app.controllers.batch_controller import BatchController
    from stridit.app.queue_dialog import QueueDialog
    from stridit.pipeline.batch_queue import BatchJob, BatchQueueStore

    store = BatchQueueStore(tmp_path / "queue.json")
    ctrl = BatchController(win=None, store=store)
    dlg = QueueDialog(None, ctrl)
    try:
        # 0 jobs -> stacked empty state active (index 0)
        assert dlg.content_stack.currentIndex() == 0
        assert not dlg.cancel_queue_btn.isEnabled()

        # Add 1 job -> swaps to styled table (index 1) with human preset label
        store.add_job(
            BatchJob(
                project_path=str(tmp_path / "shot.stridit"),
                label="shot_01",
                preset_id="prores422hq_gray",
                output_dir=str(tmp_path / "out"),
            )
        )
        dlg.refresh()
        assert dlg.content_stack.currentIndex() == 1
        preset_widget = dlg.table.cellWidget(0, 2)
        assert isinstance(preset_widget, QLabel)
        assert "ProRes 422 HQ" in preset_widget.text()
        assert "prores422hq_gray" not in preset_widget.text()
    finally:
        dlg.close()


def test_layer5_marker_export_dialog_pluralization_and_empty_guidance() -> None:
    _ensure_app()
    from stridit.app.marker_export_dialog import MarkerExportDialog
    from stridit.pipeline.markers import build_markers

    empty_dlg = MarkerExportDialog([])
    try:
        assert empty_dlg.count_label.text() == "No markers available"
        assert not empty_dlg.empty_notice.isHidden()
        assert empty_dlg.footer.confirm_btn.text() == "Export Markers…"
        assert not empty_dlg.footer.confirm_btn.isEnabled()
    finally:
        empty_dlg.close()

    one_dlg = MarkerExportDialog(build_markers(locked_frames=[10]))
    try:
        assert one_dlg.count_label.text() == "1 marker selected"
        assert one_dlg.empty_notice.isHidden()
        assert one_dlg.footer.confirm_btn.isEnabled()
    finally:
        one_dlg.close()


def test_zero_qgroupbox_in_app_ui() -> None:
    repo = Path(__file__).resolve().parents[2]
    app_root = repo / "src" / "stridit" / "app"
    hits: list[str] = []
    for py_file in sorted(app_root.rglob("*.py")):
        if py_file.name in {"theme.py", "primitives.py"}:
            continue
        text = py_file.read_text(encoding="utf-8")
        if "QGroupBox" in text:
            hits.append(str(py_file.relative_to(repo)))
    assert hits == [], f"QGroupBox found in: {hits}"


def test_layer6_settings_dialog_humanized_labels_and_zero_groupbox(tmp_path: Path) -> None:
    _ensure_app()
    from PySide6.QtWidgets import QGroupBox

    from stridit.app.settings_dialog import SettingsDialog
    from stridit.core.hardware import HardwareReport

    hw = HardwareReport(
        gpus=(),
        driver_version=None,
        driver_meets_minimum=False,
        selected_gpu_index=None,
        data_root_free_gb=50.0,
        power_source="ac",
    )
    dlg = SettingsDialog(config=AppConfig(), hardware=hw, data_root=tmp_path)
    try:
        assert dlg.findChildren(QGroupBox) == []
        labels = [dlg.detail_combo.itemText(i) for i in range(dlg.detail_combo.count())]
        data = [float(dlg.detail_combo.itemData(i)) for i in range(dlg.detail_combo.count())]
        assert labels == ["Fast (720p)", "Balanced (1080p)", "Full Detail (Native)"]
        assert data == pytest.approx([0.42, 0.94, 2.07])
        assert dlg.refine_edges_check.text() == "Smooth edge transitions"
        assert dlg.power_value_label.text() == "AC Power"
    finally:
        dlg.close()


def test_layer6_model_manager_cards_hidden_verified_btn_and_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ensure_app()
    from stridit.core.models import ModelStatus

    fake_statuses = [
        ModelStatus(
            name="edgetam",
            filename="edgetam.pt",
            expected_sha256="A" * 64,
            resolved_path=tmp_path / "edgetam.pt",
            state="verified",
            size_bytes=56116523,
            detail="SHA-256 verified.",
        ),
        ModelStatus(
            name="matanyone_e",
            filename="matanyone_e.pth",
            expected_sha256="B" * 64,
            resolved_path=None,
            state="missing",
            size_bytes=0,
            detail="Missing.",
        ),
    ]
    monkeypatch.setattr(
        "stridit.app.model_manager_dialog.inspect_all_models",
        lambda verify_hash=True: fake_statuses,
    )
    dlg = ModelManagerDialog(config=AppConfig(models_dir=str(tmp_path)), verify_on_open=False)
    try:
        assert dlg.download_buttons["edgetam"].isHidden()
        assert "Ready" in dlg.status_pills["edgetam"].text()
        assert not dlg.download_buttons["matanyone_e"].isHidden()
        assert dlg.details_panels["edgetam"].isHidden()
        dlg.details_buttons["edgetam"].click()
        assert not dlg.details_panels["edgetam"].isHidden()
    finally:
        dlg.close()


def test_layer6_first_run_shortcuts_and_about_dialogs() -> None:
    _ensure_app()
    from PySide6.QtWidgets import QGroupBox

    from stridit.app.about_dialog import AboutDialog
    from stridit.app.ui.primitives import KeycapSequence

    fr = FirstRunDialog(config=AppConfig())
    try:
        assert fr.findChildren(QGroupBox) == []
        assert fr.continue_btn.text() == "Get Started"
    finally:
        fr.close()

    sd = ShortcutsDialog()
    try:
        assert len(sd.findChildren(KeycapSequence)) == len(SHORTCUT_ENTRIES)
        assert sd.footer.confirm_btn.property("variant") != "primary"
        sd.search_edit.setText("zzz_no_match")
        assert sd.content_stack.currentIndex() == 1
        assert "zzz_no_match" in sd.empty_label.text()
        sd.clear_filter_btn.click()
        assert sd.content_stack.currentIndex() == 0
    finally:
        sd.close()

    ab = AboutDialog()
    try:
        assert ab.licenses_view.toPlainText()
        assert ab.footer.confirm_btn.property("variant") != "primary"
    finally:
        ab.close()
