"""Real-GPU integration tests for T-U01 (Final matting UI stalls) and T-U02 (10x matting cancel)."""

from __future__ import annotations

import contextlib
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pynvml  # type: ignore[import-untyped]
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from stridit.app.main_window import MainWindow
from stridit.core.config import AppConfig
from stridit.core.hardware import probe_hardware
from stridit.core.identity import shm_block_name
from stridit.core.ipc_schemas import MatteRunChunkShmCmd, MediaCropChunkShmCmd
from stridit.core.protocol import Message
from stridit.core.shm import ShmChunkBuffer
from stridit.core.supervisor import WorkerSupervisor
from stridit.pipeline.matting import plan_matting_chunks, prepare_first_mask_crop
from tests.conftest import UIStallWatchdog

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]

C9_PATH = Path(r".stridit_dev\fixtures\clips\C9_person_1080p.mp4")


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    assert isinstance(app, QApplication)
    return app


def _nvml_used_mb() -> float:
    pynvml.nvmlInit()
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return float(pynvml.nvmlDeviceGetMemoryInfo(h).used) / (1024**2)
    finally:
        pynvml.nvmlShutdown()


@pytest.mark.gpu
@pytest.mark.serial_watchdog
def test_tu01_final_matting_no_ui_stalls(
    tmp_path: Path,
    ui_stall_watchdog: UIStallWatchdog,
) -> None:
    """T-U01 (NFR-P6): Active Final matting + scrubbing/zooming has 0 UI stalls > 100 ms."""
    hw = probe_hardware()
    if not hw.ai_ready or not C9_PATH.is_file():
        pytest.skip("NVIDIA GPU or C9_person_1080p.mp4 unavailable")

    app = _qapp()
    win = MainWindow(config=AppConfig(), hardware_report=hw, show_error_dialogs=False)
    hb_timer = QTimer(win)
    hb_timer.setInterval(10)
    hb_timer.timeout.connect(ui_stall_watchdog.heartbeat)
    try:
        win.open_video(C9_PATH)
        deadline = time.monotonic() + 30.0
        while win.current_source_info is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        assert win.current_source_info is not None
        assert win._mask_store is not None

        # Seed 48 frames with a valid subject mask so start_matting runs a real 48f GPU chunk
        pw, ph = win._mask_store.width, win._mask_store.height
        seed = np.zeros((ph, pw), dtype=np.uint8)
        seed[int(ph * 0.15) : int(ph * 0.90), int(pw * 0.30) : int(pw * 0.70)] = 255
        for fidx in range(48):
            win._mask_store.put_mask(fidx, seed, key_flag="ai")

        hb_timer.start()
        ui_stall_watchdog.heartbeat()
        ui_stall_watchdog.warnings_ms.clear()
        ui_stall_watchdog.violations_ms.clear()

        jid = win.start_matting(0, 47)
        assert jid
        t_end = time.monotonic() + 120.0
        step = 0
        while win._active_matte_run_id is not None and time.monotonic() < t_end:
            # Actively scrub timeline and zoom viewer at ~20 Hz during Final matting
            if step % 10 == 0:
                win._on_timeline_scrub((step // 10) % 48)
                win.viewer_panel.set_zoom(1.0 + ((step // 10) % 4) * 0.25)
            app.processEvents()
            time.sleep(0.005)
            step += 1
        assert win._active_matte_run_id is None, "Matting job did not finish in time"

        assert not ui_stall_watchdog.violations_ms, (
            f"Detected UI stalls > 100 ms during Final matting: {ui_stall_watchdog.violations_ms}"
        )
    finally:
        hb_timer.stop()
        win.close()


@pytest.mark.gpu
def test_tu02_matting_cancel_10x(tmp_path: Path) -> None:
    """T-U02 (NFR-P7): 10 consecutive matting cancels each stop in <= 2.0 s with zero leaks."""
    hw = probe_hardware()
    if not hw.ai_ready or not C9_PATH.is_file():
        pytest.skip("NVIDIA GPU or C9_person_1080p.mp4 unavailable")

    vram_before = _nvml_used_mb()
    progress_seen = threading.Event()
    matte_done = threading.Event()
    matte_payload: dict[str, Any] = {}

    def _on_event(role: str, msg: Message) -> None:
        if role == "matting":
            if msg.name == "progress":
                progress_seen.set()
            elif msg.name == "matte.done":
                matte_payload.clear()
                matte_payload.update(msg.payload)
                matte_done.set()

    cancel_times: list[float] = []
    work_dir = tmp_path / "tu02_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    tu02_in_buf = tu02_seed_buf = tu02_out_buf = None

    try:
        with WorkerSupervisor(on_event=_on_event) as sup:
            sup.start_worker("media", handshake_timeout=15.0)
            info = (
                sup.send_command(
                    "media",
                    "media.open",
                    {"path": str(C9_PATH), "session_id": "tu02sess", "session_dir": str(work_dir)},
                )
                .result(timeout=60.0)
                .payload
            )
            full_w, full_h = int(info["display_w"]), int(info["display_h"])
            pw, ph = 1280, 720
            seed = np.zeros((ph, pw), dtype=np.uint8)
            seed[int(ph * 0.15) : int(ph * 0.90), int(pw * 0.30) : int(pw * 0.70)] = 255
            plan = plan_matting_chunks(
                0, 47, lambda _i: seed, pw, ph, full_w, full_h, budget_mp=0.42
            )[0]
            assert plan.crop_box is not None
            seed_crop = prepare_first_mask_crop(
                seed, plan.crop_box, plan.matte_w, plan.matte_h, full_w, full_h
            )
            tu02_in_bytes = plan.count * plan.matte_w * plan.matte_h * 3
            tu02_seed_bytes = plan.matte_w * plan.matte_h
            tu02_out_bytes = plan.count * plan.matte_w * plan.matte_h
            tu02_in_buf = ShmChunkBuffer(
                shm_block_name("tu02sess", "mi0", plan.chunk_index), tu02_in_bytes, create=True
            )
            tu02_seed_buf = ShmChunkBuffer(
                shm_block_name("tu02sess", "ms0", plan.chunk_index), tu02_seed_bytes, create=True
            )
            tu02_out_buf = ShmChunkBuffer(
                shm_block_name("tu02sess", "mo0", plan.chunk_index), tu02_out_bytes, create=True
            )
            np.ndarray((plan.matte_h, plan.matte_w), dtype=np.uint8, buffer=tu02_seed_buf.buf)[
                :
            ] = seed_crop
            sup.send_command(
                "media",
                "media.crop_chunk_shm",
                MediaCropChunkShmCmd(
                    start=0,
                    count=plan.count,
                    box=(plan.crop_box.x0, plan.crop_box.y0, plan.crop_box.x1, plan.crop_box.y1),
                    out_w=plan.matte_w,
                    out_h=plan.matte_h,
                    shm_name=tu02_in_buf.name,
                ).to_dict(),
            ).result(timeout=180.0)

            sup.start_worker("matting", handshake_timeout=20.0)
            sup.send_command("matting", "matte.load", {"budget_mp": 0.42}).result(timeout=120.0)

            for i in range(10):
                progress_seen.clear()
                matte_done.clear()
                sup.send_command(
                    "matting",
                    "matte.run_chunk_shm",
                    MatteRunChunkShmCmd(
                        in_shm=tu02_in_buf.name,
                        seed_shm=tu02_seed_buf.name,
                        out_shm=tu02_out_buf.name,
                        w=plan.matte_w,
                        h=plan.matte_h,
                        count=plan.count,
                        warmup=2,
                    ).to_dict(),
                ).result(timeout=15.0)
                progress_seen.wait(timeout=5.0)
                t0 = time.perf_counter()
                sup.send_command("matting", "matte.cancel", {}).result(timeout=2.0)
                assert matte_done.wait(timeout=2.0), f"Cancel #{i + 1} exceeded 2.0 s"
                dt = time.perf_counter() - t0
                cancel_times.append(dt)
                assert dt <= 2.0, f"Cancel #{i + 1} took {dt:.3f} s (> 2.0 s)"
                assert matte_payload.get("cancelled") is True

            sup.stop_worker("matting")
            sup.stop_worker("media")
    finally:
        for _buf in (tu02_in_buf, tu02_seed_buf, tu02_out_buf):
            if _buf is not None:
                with contextlib.suppress(Exception):
                    _buf.close()
        shutil.rmtree(work_dir, ignore_errors=True)

    time.sleep(0.5)
    vram_after = _nvml_used_mb()
    assert (vram_after - vram_before) <= 100.0, (
        f"VRAM grew by {vram_after - vram_before:.1f} MB after 10x cancel"
    )
