"""Fast offscreen UI integration tests for M5 Final Quality Matting wiring.

import pytest


Covers ToolsPanel Refine Matte + quality selector (M3-09 gate), ViewerWidget
true 0-255 soft-alpha compositing, D-07 tracker-to-matting hand-off, MaskStore
soft-alpha + MaskStateStrip 'refined' state, cooperative cancel, and Final vs
Draft export selection.
"""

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
from PySide6.QtCore import QEventLoop
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from vmt.app.export_dialog import ExportRequest
from vmt.app.main_window import MainWindow
from vmt.app.viewer import _compose_overlay_image
from vmt.core.hardware import GpuInfo, HardwareReport
from vmt.core.protocol import Message, make_event, make_result
from vmt.core.workspace import WorkspaceManager

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]


def _ensure_offscreen_app() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if isinstance(app, QApplication):
        return app
    return QApplication([])


def _spin_until(app: QApplication, pred: Any, *, timeout_s: float = 10.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 15)
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


def _ready_hw(_data_root: Path) -> HardwareReport:
    return HardwareReport(
        gpus=(
            GpuInfo(
                index=0,
                name="NVIDIA GeForce GTX 1650 Ti",
                vram_total_mb=4096,
                vram_free_mb=3600,
                pci_bus_id="0000:01:00.0",
            ),
        ),
        driver_version="610.91",
        driver_meets_minimum=True,
        selected_gpu_index=0,
        data_root_free_gb=200.0,
        power_source="ac",
    )


class _FakeMatteSupervisor:
    """In-memory WorkerSupervisor stub for fast offscreen UI/M5 tests."""

    def __init__(self, *, slow_matte: bool = False) -> None:
        self.on_event: Any = None
        self.running: set[str] = set()
        self.stopped_history: list[str] = []
        self.exported_frames: list[bytes] = []
        self.slow_matte = slow_matte
        self._cancel_matte = threading.Event()
        self._source_info: dict[str, Any] = {
            "path": "D:/fake/clip.mp4",
            "container": "mp4",
            "codec": "h264",
            "display_w": 64,
            "display_h": 48,
            "coded_w": 64,
            "coded_h": 48,
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
            "vfr": False,
            "frame_count": 4,
            "duration_s": 4 / 24.0,
            "warnings": [],
        }

    def is_running(self, role: str) -> bool:
        return role in self.running

    def start_worker(self, role: str, **_kwargs: Any) -> dict[str, Any]:
        # Enforce D-07 mutual exclusion in stub too
        if role in {"tracker", "matting"}:
            other = "matting" if role == "tracker" else "tracker"
            assert other not in self.running, f"D-07 violation: {other} still running!"
        self.running.add(role)
        return {"role": role, "v": 1}

    def stop_worker(self, role: str, **_kwargs: Any) -> None:
        if role in self.running:
            self.running.remove(role)
            self.stopped_history.append(role)

    def shutdown_all(self) -> None:
        self.running.clear()

    def send_command(
        self, role: str, name: str, payload: dict[str, Any] | None = None
    ) -> Future[Message]:
        fut: Future[Message] = Future()
        p = payload or {}
        if name == "media.open":
            fut.set_result(make_result(name, "1", self._source_info))
        elif name == "media.crop_chunk_shm":
            fut.set_result(
                make_result(name, "1", {"shm_name": str(p["shm_name"]), "count": p["count"]})
            )
        elif name == "matte.run_chunk_shm":
            from vmt.core.shm import ShmChunkBuffer

            self._cancel_matte.clear()
            out_shm = str(p["out_shm"])
            cnt = int(p["count"])
            w_m = int(p["w"])
            h_m = int(p["h"])

            def _bg_shm() -> None:
                grad = np.tile(np.linspace(0, 255, w_m, dtype=np.uint8), (h_m, 1))
                with ShmChunkBuffer(out_shm, create=False) as out_buf:
                    out_view = np.ndarray((cnt, h_m, w_m), dtype=np.uint8, buffer=out_buf.buf)
                    for i in range(cnt):
                        if self._cancel_matte.is_set():
                            break
                        if self.slow_matte:
                            time.sleep(0.08)
                        out_view[i] = grad
                        if self.on_event is not None:
                            self.on_event(
                                "matting",
                                make_event("progress", {"done": i + 1, "total": cnt, "eta_s": 0.1}),
                            )
                if self.on_event is not None:
                    self.on_event(
                        "matting",
                        make_event(
                            "matte.done",
                            {
                                "out_shm": out_shm,
                                "count": cnt,
                                "cancelled": self._cancel_matte.is_set(),
                            },
                        ),
                    )

            threading.Thread(target=_bg_shm, daemon=True).start()
            fut.set_result(make_result(name, "1", {"started": True, "count": cnt}))
        elif name == "media.crop_chunk":
            out_dir = Path(str(p["dir"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(int(p["count"])):
                cv2.imwrite(
                    str(out_dir / f"{i:05d}.jpg"),
                    np.full((int(p["out_h"]), int(p["out_w"]), 3), 120, dtype=np.uint8),
                )
            fut.set_result(make_result(name, "1", {"dir": str(out_dir), "count": p["count"]}))
        elif name == "matte.run_chunk":
            self._cancel_matte.clear()
            out_dir = Path(str(p["out_dir"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            cnt = int(p["count"])

            def _bg() -> None:
                for i in range(cnt):
                    if self._cancel_matte.is_set():
                        break
                    if self.slow_matte:
                        time.sleep(0.08)
                    # Write soft alpha gradient (contains 0 < alpha < 255)
                    grad = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (24, 1))
                    cv2.imwrite(str(out_dir / f"{i:05d}.png"), grad)
                    if self.on_event is not None:
                        self.on_event(
                            "matting",
                            make_event("progress", {"done": i + 1, "total": cnt, "eta_s": 0.1}),
                        )
                if self.on_event is not None:
                    self.on_event(
                        "matting",
                        make_event(
                            "matte.done",
                            {
                                "out_dir": str(out_dir),
                                "count": cnt,
                                "cancelled": self._cancel_matte.is_set(),
                            },
                        ),
                    )

            threading.Thread(target=_bg, daemon=True).start()
            fut.set_result(make_result(name, "1", {"started": True}))
        elif name == "matte.cancel":
            self._cancel_matte.set()
            fut.set_result(make_result(name, "1", {"cancelled": True}))
        elif name == "export.start":
            self.exported_frames.clear()
            dest = Path(str(p["dest"]))
            dest.parent.mkdir(parents=True, exist_ok=True)
            partial = dest.with_suffix(".mov.partial")
            partial.write_bytes(b"partial")
            fut.set_result(make_result(name, "1", {"partial_path": str(partial)}))
        elif name == "export.frame":
            from vmt.core.shm import FrameDescriptor, read_shm_frame

            desc = FrameDescriptor.from_dict(p["frame"])
            self.exported_frames.append(read_shm_frame(desc))
            fut.set_result(make_result(name, "1", {"ack": desc.shm}))
        elif name == "export.finish":
            fut.set_result(make_result(name, "1", {"path": "D:/fake/out.mov"}))
        else:
            fut.set_result(make_result(name, "1", {}))
        return fut


def test_viewer_soft_alpha_compositing_modes() -> None:
    _ensure_offscreen_app()
    base_rgb = np.full((16, 16, 3), 200, dtype=np.uint8)
    qimg = QImage(base_rgb.data, 16, 16, 16 * 3, QImage.Format.Format_RGB888).copy()
    soft = np.full((16, 16), 128, dtype=np.uint8)

    chk = _compose_overlay_image(qimg, soft, "checkerboard")
    assert chk.format() == QImage.Format.Format_RGBA8888
    assert chk.pixelColor(8, 8).alpha() == 128

    grn = _compose_overlay_image(qimg, soft, "green")
    col = grn.pixelColor(8, 8)
    # Blended between 200 and [0, 177, 64] at ~50%
    assert 80 < col.red() < 120
    assert 170 < col.green() < 200

    mat = _compose_overlay_image(qimg, soft, "matte")
    assert mat.pixelColor(8, 8).red() == 128

    fil = _compose_overlay_image(qimg, soft, "fill")
    assert fil.pixelColor(8, 8).red() > 190


def test_tools_panel_matting_controls_and_m309_gate(vmt_data_dir: Path) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=vmt_data_dir)
    no_gpu = HardwareReport(
        gpus=(),
        driver_version=None,
        driver_meets_minimum=False,
        selected_gpu_index=None,
        data_root_free_gb=100.0,
        power_source="ac",
    )
    win = MainWindow(workspace=ws, hardware_report=no_gpu, show_error_dialogs=False)
    win.tools_panel.set_clip_loaded(True)
    assert not win.tools_panel.refine_matte_btn.isEnabled()
    assert not win.tools_panel.matte_quality_combo.isEnabled()
    win.close()
    app.processEvents()


def test_mainwindow_refine_matte_d07_handoff_cancel_and_final_export(
    tmp_path: Path,
    vmt_data_dir: Path,
) -> None:
    app = _ensure_offscreen_app()
    ws = WorkspaceManager(data_root=vmt_data_dir)
    sup = _FakeMatteSupervisor()
    win = MainWindow(
        workspace=ws,
        supervisor=sup,  # type: ignore[arg-type]
        hardware_report=_ready_hw(vmt_data_dir),
        show_error_dialogs=False,
    )
    sup.on_event = win._on_supervisor_event

    # Simulate open clip + MaskStore with tracked binary masks + active tracker (D-07)
    session = ws.create_session(media_identity={"path": "D:/fake/clip.mp4"})
    win._active_session = session
    win._on_clip_opened(sup._source_info)
    assert win._mask_store is not None
    bin_mask = np.zeros((48, 64), dtype=np.uint8)
    bin_mask[8:40, 12:52] = 255
    for f in range(4):
        win._mask_store.put_mask(f, bin_mask, key_flag="ai")
    sup.running.add("gpu")

    # Start Refine Matte -> must stop tracker first (D-07) and store soft alpha
    win.tools_panel.matte_quality_combo.setCurrentIndex(1)  # 0.94 MP
    assert win.tools_panel.selected_matting_budget_mp() == 0.94
    job_id = win.start_matting()
    assert job_id
    assert _spin_until(
        app,
        lambda: win._active_matte_run_id is None and win._active_job_id is None,
        timeout_s=5.0,
    )
    # CR-10: the persistent GpuWorker is reused (unloads EdgeTAM in-place), not stopped
    assert "gpu" not in sup.stopped_history
    assert "gpu" in sup.running
    for f in range(4):
        assert win._mask_store.has_alpha(f)
        assert win._strip_states[f] == "refined"
        loaded_a = win._mask_store.get_alpha(f)
        assert loaded_a is not None
        assert np.count_nonzero((loaded_a > 0) & (loaded_a < 255)) > 0

    # Final export uses soft alpha (0 < alpha < 255), Draft uses binary (0/255)
    final_req = ExportRequest(
        mode="matte",
        preset="prores422hq_gray",
        dest=tmp_path / "final.mov",
        start_frame=0,
        frame_count=4,
        quality="final",
    )
    win.start_export(final_req)
    assert _spin_until(app, lambda: win._active_job_id is None, timeout_s=5.0)
    assert len(sup.exported_frames) == 4
    arr_final = np.frombuffer(sup.exported_frames[0], dtype=np.uint8)
    assert np.count_nonzero((arr_final > 0) & (arr_final < 255)) > 0

    draft_req = ExportRequest(
        mode="matte",
        preset="prores422hq_gray",
        dest=tmp_path / "draft.mov",
        start_frame=0,
        frame_count=4,
        quality="draft",
    )
    win.start_export(draft_req)
    assert _spin_until(app, lambda: win._active_job_id is None, timeout_s=5.0)
    arr_draft = np.frombuffer(sup.exported_frames[0], dtype=np.uint8)
    assert np.count_nonzero((arr_draft > 0) & (arr_draft < 255)) == 0

    # Test cooperative cancel with monotonic run ID
    sup.slow_matte = True
    prev_seq = win._matte_run_seq
    win.start_matting()
    assert win._matte_run_seq == prev_seq + 1
    win.cancel_active_job()
    assert win._cancelling_matte is True
    assert win.tools_panel.cancel_matte_btn.text() == "Cancelling..."
    assert _spin_until(
        app,
        lambda: win._active_matte_run_id is None and win._active_job_id is None,
        timeout_s=5.0,
    )
    assert "cancelled" in win.jobs_label.text().lower()

    win.close()
    app.processEvents()
