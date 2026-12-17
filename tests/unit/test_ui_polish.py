"""Offscreen UI tests for M7 Batch 1 polish (FR-F05, FR-M07 start_time badge, M5-10)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from stridit.app.inspector import InspectorPanel
from stridit.app.main_window import MainWindow
from stridit.core.config import AppConfig
from stridit.core.hardware import GpuInfo, HardwareReport


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _make_hw(*, ai_ready: bool = True, power_source: str = "ac") -> HardwareReport:
    gpu = GpuInfo(
        index=0,
        name="NVIDIA GeForce GTX 1650 Ti",
        vram_total_mb=4096,
        vram_free_mb=3500,
        pci_bus_id="0000:01:00.0",
    )
    return HardwareReport(
        gpus=(gpu,) if ai_ready else (),
        driver_version="610.91" if ai_ready else None,
        driver_meets_minimum=ai_ready,
        selected_gpu_index=0 if ai_ready else None,
        data_root_free_gb=100.0,
        power_source=power_source,  # type: ignore[arg-type]
    )


def test_inspector_start_time_offset_warning_badge() -> None:
    _qapp()
    panel = InspectorPanel()
    panel.set_source_info(
        {
            "path": "D:/clips/offset_clip.mp4",
            "codec": "h264",
            "container": "mp4",
            "display_w": 1920,
            "display_h": 1080,
            "coded_w": 1920,
            "coded_h": 1080,
            "rotation": 0,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
            "vfr": False,
            "frame_count": 24,
            "duration_s": 1.0,
            "pix_fmt": "yuv420p",
            "bit_depth": 8,
            "start_time_s": 2.5,
            "warnings": ["start_time_offset"],
        }
    )
    assert any("start time offset" in w.lower() and "+2.50 s" in w for w in panel.warning_texts)


def test_preview_matte_24f_and_power_thermal_indicators(tmp_path: Path, monkeypatch: Any) -> None:
    _qapp()
    win = MainWindow(
        config=AppConfig(),
        hardware_report=_make_hw(ai_ready=True, power_source="battery"),
        show_error_dialogs=False,
    )
    try:
        # M5-10 battery warning visible on battery, hidden on AC
        assert not win.power_label.isHidden()
        assert "battery" in win.power_label.text().lower()
        win.update_power_status("ac")
        assert win.power_label.isHidden()

        # FR-F05 Preview Matte (24f) button & Mask menu action exist
        assert win.tools_panel.preview_matte_btn.text() == "Preview Matte (24f)"
        assert win.preview_matte_action in win.mask_menu.actions()

        # Respects M3-09 hardware gating
        win.tools_panel.set_clip_loaded(True)
        assert win.tools_panel.preview_matte_btn.isEnabled()
        win.tools_panel.set_ai_enabled(False, "No GPU")
        assert not win.tools_panel.preview_matte_btn.isEnabled()
        win.tools_panel.set_ai_enabled(True, None)

        # preview_matte_24f delegates to start_matting with [current_frame, current_frame + 23]
        captured: dict[str, Any] = {}

        def _fake_start_matting(
            start_frame: int | None = None,
            end_frame: int | None = None,
            *,
            budget_mp: float | None = None,
        ) -> str:
            captured["start"] = start_frame
            captured["end"] = end_frame
            captured["budget_mp"] = budget_mp
            return "job-preview-24f"

        monkeypatch.setattr(win, "start_matting", _fake_start_matting)
        win.current_source_info = {"frame_count": 100}
        win._active_session = object()  # type: ignore[assignment]
        win._mask_store = object()  # type: ignore[assignment]
        win.playback.configure(100, 24.0)
        win.playback.set_current_frame(10)

        jid = win.preview_matte_24f()
        assert jid == "job-preview-24f"
        assert captured == {"start": 10, "end": 33, "budget_mp": None}

        # Clamps at end of clip
        win.playback.set_current_frame(90)
        win.preview_matte_24f()
        assert captured["start"] == 90
        assert captured["end"] == 99

        # Live s/f + thermal slowdown badge in job status bar
        win._active_matte_run_id = 1
        win._cancelling_matte = False
        win._on_matte_progress_ui(1, 12, 24, "0.28 s/f · ETA 3.4s · ⚠ Thermal slowdown")
        assert "0.28 s/f" in win.jobs_label.text()
        assert "Thermal slowdown" in win.jobs_label.text()
    finally:
        win._active_session = None
        win._mask_store = None
        win.close()
