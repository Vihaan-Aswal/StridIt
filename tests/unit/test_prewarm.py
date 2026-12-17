"""Unit tests for background cancellable tracker pre-warming (v0.2-B, D-07)."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from stridit.app.controllers.job_state import UiJobState
from stridit.app.main_window import MainWindow
from stridit.core.hardware import GpuInfo, HardwareReport
from stridit.core.protocol import Message, make_result
from stridit.core.workspace import WorkspaceManager
from tests.helpers import wait_until


def _ensure_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    return QApplication([])


def _fake_hw() -> HardwareReport:
    return HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="Fake GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3600,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=100.0,
        power_source="ac",
    )


class _FakeSupervisor:
    def __init__(self, *, load_delay_s: float = 0.05) -> None:
        self._running: set[str] = set()
        self.load_delay_s = load_delay_s
        self.load_started = threading.Event()
        self.stop_calls: list[str] = []
        self.concurrent_gpu_violation = False

    def is_running(self, role: str) -> bool:
        return role in self._running

    def start_worker(
        self,
        role: str,
        *,
        handshake_timeout: float = 5.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        del handshake_timeout, cancel_event
        if role in ("tracker", "matting"):
            other = "matting" if role == "tracker" else "tracker"
            if other in self._running:
                self.concurrent_gpu_violation = True
                raise RuntimeError("D-07 violation: two GPU workers running")
        self._running.add(role)
        return {"ok": True}

    def send_command(
        self, role: str, name: str, payload: dict[str, Any] | None = None
    ) -> Future[Message]:
        del role, payload
        fut: Future[Message] = Future()

        def _finish() -> None:
            if name == "track.load":
                self.load_started.set()
            time.sleep(self.load_delay_s)
            if not fut.done():
                fut.set_result(make_result(name, "1", {"ok": True}))

        threading.Thread(target=_finish, daemon=True).start()
        return fut

    def stop_worker(self, role: str, *, timeout: float = 2.0) -> None:
        del timeout
        self.stop_calls.append(role)
        self._running.discard(role)

    def shutdown_all(self) -> None:
        self._running.clear()


def _verified_status() -> Any:
    return SimpleNamespace(state="verified")


def test_prewarm_transitions_idle_to_prewarming_to_idle(stridit_data_dir: Path) -> None:
    app = _ensure_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    sup = _FakeSupervisor(load_delay_s=0.05)
    win = MainWindow(
        workspace=ws,
        supervisor=sup,  # type: ignore[arg-type]
        hardware_report=_fake_hw(),
        show_error_dialogs=False,
    )
    try:
        sess = ws.create_session(media_identity={"path": "clip.mp4"})
        win._active_session = sess
        with patch("stridit.app.controllers.track_controller.inspect_model_status") as m_stat:
            m_stat.return_value = _verified_status()
            started = win.track_ctrl.start_prewarm(sess)
            assert started is True
            assert win.job_state.state == UiJobState.PREWARMING

            assert wait_until(
                lambda: (app.processEvents(), win._tracker_loaded)[1],
                timeout=5.0,
            )
            assert wait_until(
                lambda: (app.processEvents(), win.job_state.state == UiJobState.IDLE)[1],
                timeout=5.0,
            )
            assert not sup.concurrent_gpu_violation
    finally:
        win.close()
        app.processEvents()


def test_prewarm_cancels_cleanly_on_close_and_d07_matting(stridit_data_dir: Path) -> None:
    app = _ensure_app()
    ws = WorkspaceManager(data_root=stridit_data_dir)
    sup = _FakeSupervisor(load_delay_s=1.0)
    win = MainWindow(
        workspace=ws,
        supervisor=sup,  # type: ignore[arg-type]
        hardware_report=_fake_hw(),
        show_error_dialogs=False,
    )
    try:
        sess = ws.create_session(media_identity={"path": "clip.mp4"})
        win._active_session = sess
        with patch("stridit.app.controllers.track_controller.inspect_model_status") as m_stat:
            m_stat.return_value = _verified_status()
            assert win.track_ctrl.start_prewarm(sess) is True
            assert sup.load_started.wait(timeout=2.0)

            # Matting load must cancel prewarm cleanly on persistent GpuWorker (CR-10 / D-07)
            win.matte_ctrl._ensure_matting_loaded(0.42)
            assert not sup.concurrent_gpu_violation
            assert "gpu" in sup.stop_calls
            assert sup.is_running("gpu")
            assert win._matting_loaded
            assert not win._tracker_loaded
    finally:
        win.close()
        app.processEvents()
