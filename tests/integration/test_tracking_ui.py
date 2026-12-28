"""Offscreen UI integration tests for M3-09 hardware gate and M3-11 prompt/track/export."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PySide6.QtCore import QEventLoop
from PySide6.QtWidgets import QApplication

from stridit.app.export_dialog import ExportRequest
from stridit.app.main_window import MainWindow
from stridit.core.errors import MessageKey, format_user_message
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.models import resolve_model_path
from stridit.core.protocol import Message, make_result
from stridit.core.shm import ShmSenderChannel
from stridit.core.workspace import WorkspaceManager
from stridit.pipeline.fidelity import probe_export_fidelity


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def _spin_until(app: QApplication, predicate: Callable[[], bool], timeout_s: float = 15.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
        if predicate():
            return True
        time.sleep(0.005)
    return False


@pytest.mark.parametrize(
    ("hw_report", "expected_substr"),
    [
        (
            HardwareReport(
                gpus=(),
                driver_version=None,
                driver_meets_minimum=False,
                selected_gpu_index=None,
                data_root_free_gb=50.0,
                power_source="ac",
            ),
            format_user_message(MessageKey.NO_SUPPORTED_GPU, gpu="none"),
        ),
        (
            HardwareReport(
                gpus=(GpuInfo(0, "GTX 1050 2GB", 2048, 1800, "0000:01:00.0"),),
                driver_version="610.91",
                driver_meets_minimum=True,
                selected_gpu_index=0,
                data_root_free_gb=50.0,
                power_source="ac",
            ),
            format_user_message(MessageKey.NO_SUPPORTED_GPU, gpu="GTX 1050 2GB"),
        ),
        (
            HardwareReport(
                gpus=(GpuInfo(0, "GTX 1650 Ti", 4096, 3500, "0000:01:00.0"),),
                driver_version="550.10",
                driver_meets_minimum=False,
                selected_gpu_index=0,
                data_root_free_gb=50.0,
                power_source="ac",
            ),
            format_user_message(MessageKey.DRIVER_TOO_OLD, min="560.94"),
        ),
    ],
)
def test_m3_09_hardware_gate_disables_ai_with_exact_message(
    stridit_data_dir: Path,
    synthetic_clip_factory: Callable[..., Path],
    hw_report: HardwareReport,
    expected_substr: str,
) -> None:
    app = _ensure_offscreen_app()
    clip = synthetic_clip_factory(name="hw.mp4", width=320, height=180, fps=24, duration_sec=0.5)
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, hardware_report=hw_report, show_error_dialogs=False)
    win.show()
    app.processEvents()

    try:
        assert win.tools_panel.ai_warning_label.isVisible() is True
        assert expected_substr in win.tools_panel.ai_warning_label.text()
        assert win.tools_panel.track_forward_btn.isEnabled() is False

        # Clip open/inspect/scrub still works cleanly without AI GPU
        win.open_video(clip)
        assert _spin_until(app, lambda: win.current_source_info is not None)
        assert _spin_until(app, lambda: win.viewer_panel.current_index == 0)
        assert win.tools_panel.track_forward_btn.isEnabled() is False
        assert win.tools_panel.point_btn.isEnabled() is False
        assert win.tools_panel.pan_btn.isEnabled() is True
    finally:
        win.close()
        app.processEvents()


def test_m3_11_prompt_and_export_with_mask_store(
    tmp_path: Path,
    stridit_data_dir: Path,
    synthetic_clip_factory: Callable[..., Path],
) -> None:
    """Verify MainWindow prompt -> MaskStore -> MaskStateStrip -> Export pipeline."""
    app = _ensure_offscreen_app()
    clip = synthetic_clip_factory(name="ui_m3.mp4", width=320, height=180, fps=24, duration_sec=0.5)
    ws = WorkspaceManager(data_root=stridit_data_dir)
    hw_ok = HardwareReport(
        gpus=(GpuInfo(0, "GTX 1650 Ti", 4096, 3500, "0000:01:00.0"),),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=50.0,
        power_source="ac",
    )
    win = MainWindow(workspace=ws, hardware_report=hw_ok, show_error_dialogs=False)
    win.show()
    app.processEvents()

    chan = ShmSenderChannel("uim3", "tracker")
    orig_is_running = win.supervisor.is_running
    orig_start = win.supervisor.start_worker
    orig_send = win.supervisor.send_command

    fake_tracker_running = False

    def _is_running(role: str) -> bool:
        if role in ("tracker", "gpu"):
            return fake_tracker_running
        return orig_is_running(role)

    def _start_worker(role: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal fake_tracker_running
        if role in ("tracker", "gpu"):
            fake_tracker_running = True
            return {"role": role, "pid": 99999, "v": 1}
        return orig_start(role, **kwargs)

    def _send_command(
        role: str, name: str, payload: dict[str, Any] | None = None
    ) -> Future[Message]:
        if role in ("tracker", "gpu"):
            fut: Future[Message] = Future()
            if name == "track.prompt":
                mask = np.zeros((180, 320), dtype=np.uint8)
                mask[40:140, 80:240] = 255
                desc = chan.send_frame(mask.tobytes(), w=320, h=180, fmt="gray8")
                fut.set_result(
                    make_result(name, "1", {"mask": desc.to_dict(), "frame": 0, "area_px": 16000})
                )
            elif name == "shm.ack" and payload:
                chan.ack(str(payload["shm"]))
                fut.set_result(make_result(name, "1", {"acked": True}))
            else:
                fut.set_result(make_result(name, "1", {"ok": True}))
            return fut
        return orig_send(role, name, payload)

    win.supervisor.is_running = _is_running  # type: ignore[method-assign]
    win.supervisor.start_worker = _start_worker  # type: ignore[method-assign]
    win.supervisor.send_command = _send_command  # type: ignore[method-assign]

    try:
        win.open_video(clip)
        assert _spin_until(app, lambda: win.current_source_info is not None)
        assert _spin_until(app, lambda: win.viewer_panel.current_index == 0)

        # Prompt frame 0 -> MaskStore stores locked mask & MaskStateStrip updates
        win._on_point_prompted(160.0, 90.0, 1)
        assert _spin_until(app, lambda: win._strip_states.get(0) == "locked")
        assert win._mask_store is not None
        assert _spin_until(
            app, lambda: win._mask_store is not None and win._mask_store.get_key_flag(0) == "locked"
        )

        # Export using real MaskStore + ExportWorker
        dest = tmp_path / "m3_ui_out.mov"
        win.start_export(
            ExportRequest(
                mode="matte",
                preset="prores422hq_gray",
                dest=dest,
                start_frame=0,
                frame_count=12,
                overwrite=False,
                quality="draft",
            )
        )
        assert _spin_until(app, lambda: win.last_export_path is not None)
        assert dest.is_file()
        ft = probe_export_fidelity(dest)
        assert (ft.frame_count, ft.display_w, ft.display_h) == (12, 320, 180)
    finally:
        chan.close()
        win.close()
        app.processEvents()


@pytest.mark.gpu
@pytest.mark.xdist_group("gpu")
def test_m3_real_gpu_cold_start_prompt_and_coalescing(stridit_data_dir: Path) -> None:
    c9_clip = Path(r".stridit_dev\fixtures\clips\C9_person_1080p.mp4")
    if resolve_model_path("edgetam") is None or not c9_clip.exists():
        pytest.skip("EdgeTAM weights or C9_person_1080p.mp4 not accessible")

    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    if not win.hardware.ai_ready:
        win.close()
        pytest.skip("CUDA GPU not ready")
    win.show()
    app.processEvents()

    try:
        win.open_video(c9_clip)
        assert _spin_until(
            app,
            lambda: win.current_source_info is not None and win._mask_store is not None,
            timeout_s=20.0,
        )
        assert win.tools_panel.point_btn.isChecked() is True

        # Rapid burst of 5 clicks during cold start with zero sleep
        for i in range(5):
            win.viewer_panel.point_prompted.emit(930.0 + i * 2.0, 466.0, 1)

        assert _spin_until(
            app,
            lambda: (
                not win._prompt_inflight
                and win._mask_store is not None
                and win._mask_store.get_mask(0) is not None
            ),
            timeout_s=90.0,
        )
        assert win.last_error_message is None
        assert win._mask_store is not None
        mask_u8 = win._mask_store.get_mask(0)
        assert mask_u8 is not None
        assert int(np.max(mask_u8)) == 255
        assert int((mask_u8 > 0).sum()) > 100
        assert win.viewer_panel._mask_u8 is not None
    finally:
        win.close()
        app.processEvents()


@pytest.mark.gpu
@pytest.mark.xdist_group("gpu")
def test_m3_real_gpu_tracking_prompts_and_cancel_recovery(stridit_data_dir: Path) -> None:
    c9_clip = Path(r".stridit_dev\fixtures\clips\C9_person_1080p.mp4")
    if resolve_model_path("edgetam") is None or not c9_clip.exists():
        pytest.skip("EdgeTAM weights or C9_person_1080p.mp4 not accessible")

    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    win = MainWindow(workspace=ws, show_error_dialogs=False)
    if not win.hardware.ai_ready:
        win.close()
        pytest.skip("CUDA GPU not ready")
    win.show()
    app.processEvents()

    def _assert_range_non_collapsing(area_f0: int) -> None:
        assert win._mask_store is not None
        for fidx in (0, 5, 10, 15, 20, 25, 30):
            m = win._mask_store.get_mask(fidx)
            assert m is not None, f"Missing mask at frame {fidx}"
            area = int(np.count_nonzero(m))
            assert 0.35 * area_f0 <= area <= 2.5 * area_f0, (
                f"Collapsed/exploded mask at frame {fidx}: area={area} vs f0={area_f0}"
            )

    def _wait_idle() -> None:
        assert _spin_until(
            app,
            lambda: win._active_track_run_id is None and win._active_job_id is None,
            timeout_s=90.0,
        )

    try:
        win.open_video(c9_clip)
        assert _spin_until(
            app,
            lambda: win.current_source_info is not None and win._mask_store is not None,
            timeout_s=20.0,
        )
        store = win._mask_store
        assert store is not None
        win.playback.set_current_frame(0, emit=False)
        win.set_in_point()
        win.playback.set_current_frame(30, emit=False)
        win.set_out_point()
        win.playback.set_current_frame(0, emit=False)

        # (a) 2-point prompt -> track 0..30
        win.viewer_panel.point_prompted.emit(620.0, 310.0, 1)
        win.viewer_panel.point_prompted.emit(630.0, 260.0, 1)
        assert _spin_until(
            app,
            lambda: not win._prompt_inflight and store.get_mask(0) is not None,
            timeout_s=60.0,
        )
        m0_a = store.get_mask(0)
        assert m0_a is not None
        area_f0_a = int(np.count_nonzero(m0_a))
        assert area_f0_a > 5000
        win.start_tracking("range")
        _wait_idle()
        assert win.last_error_message is None
        _assert_range_non_collapsing(area_f0_a)

        # (b) Box prompt -> track 0..30
        win.playback.set_current_frame(0, emit=False)
        win.clear_frame_prompts()
        ys, xs = np.where(m0_a > 127)
        x0, x1 = float(np.min(xs)), float(np.max(xs))
        y0, y1 = float(np.min(ys)), float(np.max(ys))
        win.viewer_panel.box_prompted.emit(x0, y0, x1, y1)
        assert _spin_until(
            app,
            lambda: not win._prompt_inflight and store.get_key_flag(0) == "locked",
            timeout_s=30.0,
        )
        m0_b = store.get_mask(0)
        assert m0_b is not None
        area_f0_b = int(np.count_nonzero(m0_b))
        assert area_f0_b > 5000
        win.start_tracking("range")
        _wait_idle()
        assert win.last_error_message is None
        _assert_range_non_collapsing(area_f0_b)

        # (c) 15-pos + 5-neg point prompt -> track 0..30
        win.playback.set_current_frame(0, emit=False)
        win.clear_frame_prompts()
        bys, bxs = np.where(m0_a == 0)
        rng = np.random.default_rng(7)
        pi = rng.choice(len(xs), size=15, replace=False)
        ni = rng.choice(len(bxs), size=5, replace=False)
        for idx_p in pi:
            win.viewer_panel.point_prompted.emit(float(xs[idx_p]), float(ys[idx_p]), 1)
        for idx_n in ni:
            win.viewer_panel.point_prompted.emit(float(bxs[idx_n]), float(bys[idx_n]), 0)
        assert _spin_until(
            app,
            lambda: not win._prompt_inflight and store.get_key_flag(0) == "locked",
            timeout_s=30.0,
        )
        m0_c = store.get_mask(0)
        assert m0_c is not None
        area_f0_c = int(np.count_nonzero(m0_c))
        assert area_f0_c > 5000
        win.start_tracking("range")
        _wait_idle()
        assert win.last_error_message is None
        _assert_range_non_collapsing(area_f0_c)

        # (d) Cancel mid-flight -> confirm <= 2.5s stop -> fresh track 0..30
        win.start_tracking("range")
        time.sleep(0.1)
        t_cancel0 = time.perf_counter()
        win.cancel_active_job()
        assert win.tools_panel.cancel_track_btn.isVisible() is True
        assert win.tools_panel.cancel_track_btn.isEnabled() is False
        _wait_idle()
        cancel_dt = time.perf_counter() - t_cancel0
        assert cancel_dt <= 2.5
        assert win.tools_panel.cancel_track_btn.isVisible() is False
        assert win.last_error_message is None

        win.start_tracking("range")
        _wait_idle()
        assert win.last_error_message is None
        _assert_range_non_collapsing(area_f0_c)
    finally:
        win.close()
        app.processEvents()
