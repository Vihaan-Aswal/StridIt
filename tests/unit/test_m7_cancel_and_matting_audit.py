"""Regression tests for M7-04 matting cancel hang and pipeline integrity audit (T-U02, FR-F05)."""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from tests.helpers import wait_until
from vmt.app.main_window import MainWindow
from vmt.core.config import AppConfig
from vmt.core.errors import CancelledError
from vmt.core.hardware import GpuInfo, HardwareReport
from vmt.core.protocol import Message, make_event, make_result
from vmt.core.supervisor import WorkerSupervisor
from vmt.core.workspace import WorkspaceManager
from vmt.pipeline.mask_store import MaskStore
from vmt.pipeline.matting import (
    CropBox,
    blend_overlap_alpha,
    compute_matting_size,
    paste_alpha_to_full_frame,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _app() -> QApplication:
    inst = QApplication.instance()
    if isinstance(inst, QApplication):
        return inst
    return QApplication([])


def _ready_hw() -> HardwareReport:
    return HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3800,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="560.94",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=100.0,
        power_source="ac",
    )


class _FakeSupervisor:
    """In-memory supervisor simulating cold load, crop batching, and matting chunks."""

    def __init__(
        self,
        *,
        load_delay_s: float = 0.0,
        crop_delay_s: float = 0.0,
        chunk_delay_s: float = 0.0,
    ) -> None:
        self.load_delay_s = load_delay_s
        self.crop_delay_s = crop_delay_s
        self.chunk_delay_s = chunk_delay_s
        self._running: set[str] = {"media"}
        self._on_event: Any = None
        self.load_budgets: list[float] = []
        self.stop_calls: list[str] = []
        self.crop_calls: list[dict[str, Any]] = []
        self._chunk_cancel = threading.Event()
        self._load_stop = threading.Event()

    def set_event_callback(self, cb: Any) -> None:
        self._on_event = cb

    def is_running(self, role: str) -> bool:
        return role in self._running

    def start_worker(
        self,
        role: str,
        *,
        handshake_timeout: float = 5.0,
        is_restart: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        del handshake_timeout, is_restart
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError(f"Cancelled starting worker {role!r}")
        self._running.add(role)
        self._load_stop.clear()
        return {"role": role, "ok": True}

    def stop_worker(self, role: str, *, timeout: float = 2.0) -> None:
        del timeout
        self.stop_calls.append(role)
        self._running.discard(role)
        if role in ("matting", "gpu"):
            self._load_stop.set()
            self._chunk_cancel.set()

    def shutdown_all(self) -> None:
        for r in list(self._running):
            self.stop_worker(r)

    def send_command(
        self,
        role: str,
        name: str,
        payload: dict[str, Any] | None = None,
    ) -> Future[Message]:
        data = dict(payload or {})
        fut: Future[Message] = Future()

        if role in ("matting", "gpu") and name == "matte.load":
            self.load_budgets.append(float(data.get("budget_mp", 0.42)))

            def _do_load() -> None:
                if self.load_delay_s > 0.0 and self._load_stop.wait(timeout=self.load_delay_s):
                    fut.set_exception(CancelledError("Worker 'matting' stopped"))
                    return
                fut.set_result(make_result(name, "1", {"vram_bytes": 1000}))

            threading.Thread(target=_do_load, daemon=True).start()
            return fut

        if role == "media" and name == "media.crop_chunk":
            self.crop_calls.append(data)

            def _do_crop() -> None:
                if self.crop_delay_s > 0.0:
                    time.sleep(self.crop_delay_s)
                out_dir = Path(str(data["dir"]))
                out_dir.mkdir(parents=True, exist_ok=True)
                count = int(data["count"])
                file_offset = int(data.get("file_offset", 0))
                out_w = int(data["out_w"])
                out_h = int(data["out_h"])
                img = np.full((out_h, out_w, 3), 128, dtype=np.uint8)
                for i in range(count):
                    cv2.imwrite(str(out_dir / f"{file_offset + i:05d}.jpg"), img)
                fut.set_result(make_result(name, "1", {"dir": str(out_dir), "count": count}))

            threading.Thread(target=_do_crop, daemon=True).start()
            return fut

        if role == "media" and name == "media.crop_chunk_shm":
            count = int(data["count"])

            def _do_crop_shm() -> None:
                if self.crop_delay_s > 0:
                    time.sleep(self.crop_delay_s)
                fut.set_result(
                    make_result(name, "1", {"shm_name": data["shm_name"], "count": count})
                )

            threading.Thread(target=_do_crop_shm, daemon=True).start()
            return fut

        if role in ("matting", "gpu") and name == "matte.run_chunk_shm":
            self._chunk_cancel.clear()
            count = int(data["count"])
            fut.set_result(make_result(name, "1", {"started": True, "count": count}))

            def _do_chunk_shm() -> None:
                for _i in range(count):
                    if self._chunk_cancel.wait(timeout=self.chunk_delay_s):
                        break
                if self._on_event is not None:
                    self._on_event(
                        "matting",
                        make_event(
                            "matte.done",
                            {"count": count, "cancelled": self._chunk_cancel.is_set()},
                        ),
                    )

            threading.Thread(target=_do_chunk_shm, daemon=True).start()
            return fut

        if role in ("matting", "gpu") and name == "matte.run_chunk":
            self._chunk_cancel.clear()
            out_dir = Path(str(data["out_dir"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            count = int(data["count"])
            fut.set_result(make_result(name, "1", {"started": True, "count": count}))

            def _do_chunk() -> None:
                alpha = np.full((32, 32), 200, dtype=np.uint8)
                for i in range(count):
                    if self._chunk_cancel.wait(timeout=self.chunk_delay_s):
                        break
                    cv2.imwrite(str(out_dir / f"{i:05d}.png"), alpha)
                if self._on_event is not None:
                    self._on_event(
                        "matting",
                        make_event(
                            "matte.done",
                            {"count": count, "cancelled": self._chunk_cancel.is_set()},
                        ),
                    )

            threading.Thread(target=_do_chunk, daemon=True).start()
            return fut

        if role in ("matting", "gpu") and name == "matte.cancel":
            self._chunk_cancel.set()
            fut.set_result(make_result(name, "1", {"cancelled": True}))
            return fut

        fut.set_result(make_result(name, "1", {}))
        return fut


def _setup_window_with_masks(
    tmp_path: Path, fake_sup: _FakeSupervisor, frame_count: int = 24
) -> MainWindow:
    _app()
    cfg = AppConfig()
    win = MainWindow(config=cfg, hardware_report=_ready_hw(), show_error_dialogs=False)
    win.supervisor.shutdown_all()
    win.supervisor = fake_sup  # type: ignore[assignment]
    fake_sup.set_event_callback(win._on_supervisor_event)

    session = WorkspaceManager(tmp_path / "data").create_session()
    store = MaskStore(session.session_dir / "masks", width=64, height=64)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[12:52, 16:48] = 255
    for fidx in range(frame_count):
        store.put_mask(fidx, mask, key_flag="ai")

    win._active_session = session
    win._mask_store = store
    win.current_source_info = {
        "path": str(tmp_path / "clip.mp4"),
        "frame_count": frame_count,
        "display_w": 128,
        "display_h": 128,
        "fps_num": 24,
        "fps_den": 1,
    }
    win.tools_panel.set_clip_loaded(True)
    return win


def _pump_until(pred: Any, *, timeout_s: float = 2.0) -> bool:
    app = _app()
    return wait_until(pred, timeout=timeout_s, interval=0.01, process_events=app.processEvents)


def test_supervisor_stop_worker_unblocks_pending_future() -> None:
    """WorkerSupervisor.stop_worker must immediately fail pending futures with CancelledError."""
    sup = WorkerSupervisor()
    try:
        sup.start_worker("media", handshake_timeout=5.0)
        with sup._lock:
            handle = sup._workers["media"]
            stuck: Future[Message] = Future()
            handle.pending["synthetic-stuck-id"] = stuck

        t0 = time.perf_counter()
        sup.stop_worker("media", timeout=0.5)
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0
        assert stuck.done()
        with pytest.raises(CancelledError):
            stuck.result(timeout=0.1)
    finally:
        sup.shutdown_all()


def test_supervisor_start_worker_honors_cancel_event() -> None:
    """WorkerSupervisor.start_worker aborts promptly when cancel_event is already set."""
    sup = WorkerSupervisor()
    ev = threading.Event()
    ev.set()
    try:
        t0 = time.perf_counter()
        with pytest.raises(CancelledError):
            sup.start_worker("media", handshake_timeout=5.0, cancel_event=ev)
        assert time.perf_counter() - t0 < 2.0
        assert not sup.is_running("media")
    finally:
        sup.shutdown_all()


def test_preview_matte_cancel_during_cold_load_resets_ui_and_recovers(tmp_path: Path) -> None:
    """Cancelling Preview Matte (24f) during cold matte.load must reset UI in <= 2.0 s."""
    fake_sup = _FakeSupervisor(load_delay_s=5.0, chunk_delay_s=0.005)
    win = _setup_window_with_masks(tmp_path, fake_sup, frame_count=24)
    try:
        job_id = win.preview_matte_24f(count=24)
        assert job_id
        time.sleep(0.08)

        t0 = time.perf_counter()
        win.cancel_active_job()
        assert win.cancel_job_btn.text() == "Cancelling..."
        assert win.tools_panel.cancel_matte_btn.text() == "Cancelling..."

        done = _pump_until(
            lambda: win._active_matte_run_id is None and win.cancel_job_btn.text() == "Cancel",
            timeout_s=2.0,
        )
        elapsed = time.perf_counter() - t0
        assert done, "UI stayed stuck on Cancelling... after cold-load cancel"
        assert elapsed <= 2.0
        assert not win.cancel_job_btn.isVisible()
        assert win.cancel_job_btn.isEnabled()
        assert not win.tools_panel.cancel_matte_btn.isVisible()
        assert win.tools_panel.cancel_matte_btn.text() == "Cancel Matte"
        assert win.tools_panel.preview_matte_btn.isEnabled()
        assert win.tools_panel.refine_matte_btn.isEnabled()
        assert not fake_sup.is_running("matting")

        # Subsequent preview run must succeed cleanly
        fake_sup.load_delay_s = 0.0
        job2 = win.preview_matte_24f(count=24)
        assert job2
        ok = _pump_until(lambda: win._active_matte_run_id is None, timeout_s=3.0)
        assert ok
        assert win._mask_store is not None
        assert win._mask_store.has_alpha(0)
        assert win._mask_store.has_alpha(23)
    finally:
        win.close()


def test_preview_matte_cancel_during_crop_and_mid_chunk_resets_ui(tmp_path: Path) -> None:
    """Cancelling Preview Matte (24f) during crop sub-batches or mid-chunk resets UI <= 2.0 s."""
    fake_sup = _FakeSupervisor(load_delay_s=0.0, crop_delay_s=0.08, chunk_delay_s=0.05)
    win = _setup_window_with_masks(tmp_path, fake_sup, frame_count=24)
    try:
        # Cancel during crop sub-batches
        win.preview_matte_24f(count=24)
        time.sleep(0.05)
        t0 = time.perf_counter()
        win.cancel_active_job()
        assert _pump_until(lambda: win._active_matte_run_id is None, timeout_s=2.0)
        assert time.perf_counter() - t0 <= 2.0
        assert win.cancel_job_btn.text() == "Cancel"
        assert win.tools_panel.preview_matte_btn.isEnabled()

        # Cancel mid-chunk
        fake_sup.crop_delay_s = 0.0
        fake_sup.chunk_delay_s = 0.1
        win.preview_matte_24f(count=24)
        time.sleep(0.12)
        t1 = time.perf_counter()
        win.cancel_active_job()
        assert _pump_until(lambda: win._active_matte_run_id is None, timeout_s=2.0)
        assert time.perf_counter() - t1 <= 2.0
        assert win.cancel_job_btn.text() == "Cancel"
        assert win.tools_panel.cancel_matte_btn.text() == "Cancel Matte"
    finally:
        win.close()


def test_high_detail_budget_switch_reloads_matting_vram_guard(tmp_path: Path) -> None:
    """Switching from 0.42 MP to High Detail (0.94 MP) must re-invoke matte.load."""
    fake_sup = _FakeSupervisor(load_delay_s=0.0, crop_delay_s=0.0, chunk_delay_s=0.0)
    win = _setup_window_with_masks(tmp_path, fake_sup, frame_count=8)
    try:
        win.preview_matte_24f(count=8, budget_mp=0.42)
        assert _pump_until(lambda: win._active_matte_run_id is None, timeout_s=3.0)
        assert fake_sup.load_budgets == [pytest.approx(0.42)]

        # Same budget stays warm
        win.preview_matte_24f(count=8, budget_mp=0.42)
        assert _pump_until(lambda: win._active_matte_run_id is None, timeout_s=3.0)
        assert len(fake_sup.load_budgets) == 1

        # High Detail (0.94 MP) triggers reload for MATTING_094_ESTIMATE_BYTES VRAM guard
        win.preview_matte_24f(count=8, budget_mp=0.94)
        assert _pump_until(lambda: win._active_matte_run_id is None, timeout_s=3.0)
        assert fake_sup.load_budgets == [pytest.approx(0.42), pytest.approx(0.94)]
    finally:
        win.close()


def test_matting_pipeline_integrity_odd_4k_overlap_and_clear_mask(tmp_path: Path) -> None:
    """Audit: odd-dimension + 4K paste-back, 4-frame overlap crossfade, and Clear Frame Mask."""
    # 1. Odd crop box on 4K frame
    mw, mh, _scale = compute_matting_size(1921, 1081, budget_mp=0.42)
    assert mw % 2 == 0 and mh % 2 == 0
    assert mw * mh <= 420_000
    crop_box = CropBox(x0=101, y0=53, x1=2022, y1=1134)  # 1921x1081 odd
    alpha_crop = np.full((mh, mw), 255, dtype=np.uint8)
    full_matte = paste_alpha_to_full_frame(alpha_crop, crop_box, 3840, 2160)
    assert full_matte.shape == (2160, 3840)
    assert int(full_matte[0, 0]) == 0
    assert int(full_matte[600, 1000]) == 255
    # Interior seam feathering tapers the very first pixel at crop_box.x0 > 0 to 0
    assert int(full_matte[600, crop_box.x0]) == 0

    # 2. Symmetric 4-frame overlap crossfade (weights 1/5, 2/5, 3/5, 4/5)
    prev = np.full((16, 16), 0, dtype=np.uint8)
    curr = np.full((16, 16), 255, dtype=np.uint8)
    means = [float(blend_overlap_alpha(prev, curr, i, 4).mean()) for i in range(4)]
    assert means == [
        pytest.approx(51.0),
        pytest.approx(102.0),
        pytest.approx(153.0),
        pytest.approx(204.0),
    ]

    # 3. Clear Frame Mask invalidates both binary mask and soft alpha
    fake_sup = _FakeSupervisor()
    win = _setup_window_with_masks(tmp_path, fake_sup, frame_count=4)
    try:
        assert win._mask_store is not None
        win._mask_store.put_alpha(0, np.full((64, 64), 200, dtype=np.uint8))
        assert win._mask_store.has_alpha(0)
        assert win.clear_frame_mask(0)
        assert win._mask_store.get_mask(0) is None
        assert not win._mask_store.has_alpha(0)
        assert win._mask_store.get_alpha(0) is None
    finally:
        win.close()
