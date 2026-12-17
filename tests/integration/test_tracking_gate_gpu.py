"""Fast automated Gate M3 integration tests (T-I05, T-I06, T-U01, T-U04)."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import psutil  # type: ignore[import-untyped]
import pynvml  # type: ignore[import-untyped]
import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.core.errors import MessageKey, format_user_message
from stridit.core.hardware import GpuInfo, HardwareReport, probe_hardware, worker_gpu_env
from stridit.core.models import resolve_model_path
from stridit.core.supervisor import WorkerSupervisor
from stridit.core.workspace import WorkspaceManager
from tests.conftest import UIStallWatchdog, kill_process_tree

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]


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


def _nvml_pid_on_gpu(gpu_index: int, target_pid: int) -> bool:
    candidate_pids = {target_pid}
    try:
        proc = psutil.Process(target_pid)
        candidate_pids.update(c.pid for c in proc.children(recursive=True))
    except psutil.Error:
        pass
    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        for getter_name in (
            "nvmlDeviceGetComputeRunningProcesses",
            "nvmlDeviceGetGraphicsRunningProcesses",
        ):
            getter = getattr(pynvml, getter_name, None)
            if getter is None:
                continue
            try:
                procs = getter(handle)
            except Exception:
                continue
            if any(int(getattr(p, "pid", -1)) in candidate_pids for p in procs):
                return True
        return False
    finally:
        pynvml.nvmlShutdown()


def test_m3_ti05_ti06_gpu_pinning_and_nvml(stridit_data_dir: Path) -> None:
    """T-I05 / T-I06: Hybrid-graphics GPU pinning, NVML telemetry, and UI PyTorch-free check."""
    assert "torch" not in sys.modules

    env_map = worker_gpu_env(1)
    assert env_map["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env_map["CUDA_VISIBLE_DEVICES"] == "1"

    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)

    # T-I05: Old driver (< 560.94) disables AI with docs/07 message
    old_driver_hw = HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3500,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="551.23",
        driver_meets_minimum=False,
        selected_gpu_index=0,
        data_root_free_gb=50.0,
        power_source="ac",
    )
    win_old = MainWindow(workspace=ws, hardware_report=old_driver_hw, show_error_dialogs=False)
    try:
        assert not win_old.tools_panel.track_forward_btn.isEnabled()
        assert format_user_message(MessageKey.DRIVER_TOO_OLD, min="560.94") in (
            win_old.tools_panel.ai_warning_label.text()
        )
    finally:
        win_old.close()
        app.processEvents()

    # T-I06: Real hardware check + TrackerWorker NVML PID verification
    hw = probe_hardware(stridit_data_dir)
    if not hw.ai_ready or resolve_model_path("edgetam") is None:
        pytest.skip("CUDA GPU or EdgeTAM weights not ready for T-I06")

    assert hw.selected_gpu is not None
    win = MainWindow(workspace=ws, hardware_report=hw, show_error_dialogs=False)
    try:
        assert hw.selected_gpu.name in win.gpu_label.text()
        assert win.ai_disabled_reason is None
        assert not win.tools_panel.ai_warning_label.isVisible()
    finally:
        win.close()
        app.processEvents()

    assert hw.selected_gpu_index is not None
    with WorkerSupervisor(gpu_index=hw.selected_gpu_index) as sup:
        sup.start_worker("tracker", handshake_timeout=30.0)
        pid = sup.get_pid("tracker")
        assert pid is not None
        load_msg = sup.send_command(
            "tracker",
            "track.load",
            {"vram_cap_gb": 3.2, "session_id": "ti06_test"},
        ).result(timeout=90.0)
        load_res: dict[str, Any] = load_msg.payload
        nvml_used_mb = float(load_res["nvml_used_bytes"]) / (1024 * 1024)
        torch_mb = float(load_res["vram_bytes"]) / (1024 * 1024)
        assert 0.0 < torch_mb <= 1024.0
        assert 0.0 < nvml_used_mb <= 3200.0
        assert _nvml_pid_on_gpu(hw.selected_gpu_index, pid)

    assert "torch" not in sys.modules


@pytest.mark.serial_watchdog
def test_m3_tu01_ui_stall_watchdog_during_tracking(
    stridit_data_dir: Path,
    ui_stall_watchdog: UIStallWatchdog,
) -> None:
    """T-U01: Zero UI main-thread stalls > 100 ms during prompt + active tracking."""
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

    hb_timer = QTimer(win)
    hb_timer.setInterval(10)
    hb_timer.timeout.connect(ui_stall_watchdog.heartbeat)
    hb_timer.start()
    ui_stall_watchdog.heartbeat()
    ui_stall_watchdog.warnings_ms.clear()
    ui_stall_watchdog.violations_ms.clear()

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
        win.playback.set_current_frame(20, emit=False)
        win.set_out_point()
        win.playback.set_current_frame(0, emit=False)

        win.viewer_panel.point_prompted.emit(620.0, 310.0, 1)
        assert _spin_until(
            app,
            lambda: not win._prompt_inflight and store.get_mask(0) is not None,
            timeout_s=90.0,
        )

        run_id = win.start_tracking("range")
        assert run_id is not None

        # Simulate light scrubbing/zooming while progress updates arrive
        step = 0
        deadline = time.perf_counter() + 90.0
        while time.perf_counter() < deadline:
            app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 10)
            if win._active_track_run_id is None and win._active_job_id is None:
                break
            if step % 10 == 0:
                win.viewer_panel.set_zoom(1.25 if (step // 10) % 2 == 0 else 1.0)
            step += 1
            time.sleep(0.005)

        assert win._active_track_run_id is None
        assert win.last_error_message is None
        assert ui_stall_watchdog.violations_ms == [], (
            f"UI stalls > 100 ms detected: {ui_stall_watchdog.violations_ms}"
        )
    finally:
        hb_timer.stop()
        win.close()
        app.processEvents()


def test_m3_tu04_mid_track_worker_kill_recovery(stridit_data_dir: Path) -> None:
    """T-U04: Kill TrackerWorker mid-track; recover <= 2 s cleanly and track again."""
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
        store = win._mask_store
        assert store is not None

        win.playback.set_current_frame(0, emit=False)
        win.set_in_point()
        win.playback.set_current_frame(40, emit=False)
        win.set_out_point()
        win.playback.set_current_frame(0, emit=False)

        win.viewer_panel.point_prompted.emit(620.0, 310.0, 1)
        assert _spin_until(
            app,
            lambda: not win._prompt_inflight and store.get_mask(0) is not None,
            timeout_s=90.0,
        )

        win.start_tracking("range")
        assert _spin_until(
            app,
            lambda: (
                win.supervisor.get_pid("gpu") is not None and win.export_progress_bar.value() >= 1
            ),
            timeout_s=30.0,
        )
        pid = win.supervisor.get_pid("gpu")
        assert pid is not None

        t_kill = time.perf_counter()
        kill_process_tree(pid)

        assert _spin_until(
            app,
            lambda: (
                win._active_track_run_id is None
                and win._active_job_id is None
                and win.last_error_message is not None
            ),
            timeout_s=5.0,
        )
        recover_s = time.perf_counter() - t_kill
        assert recover_s <= 2.0, f"Worker crash recovery took {recover_s:.3f} s (> 2.0 s)"
        assert win.last_error_message is not None
        assert "Traceback" not in win.last_error_message
        assert win.tools_panel.track_forward_btn.isEnabled()

        # Verify clean fresh prompt + track on the same MainWindow
        win.last_error_message = None
        win.playback.set_current_frame(0, emit=False)
        win.set_in_point()
        win.playback.set_current_frame(10, emit=False)
        win.set_out_point()
        win.playback.set_current_frame(0, emit=False)

        win.viewer_panel.point_prompted.emit(620.0, 310.0, 1)
        assert _spin_until(
            app,
            lambda: not win._prompt_inflight and store.get_mask(0) is not None,
            timeout_s=90.0,
        )
        win.start_tracking("range")
        assert _spin_until(
            app,
            lambda: win._active_track_run_id is None and win._active_job_id is None,
            timeout_s=90.0,
        )
        assert win.last_error_message is None
        for fidx in (0, 5, 10):
            m = store.get_mask(fidx)
            assert m is not None and int(np.count_nonzero(m)) > 100
    finally:
        win.close()
        app.processEvents()
