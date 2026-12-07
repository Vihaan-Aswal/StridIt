"""End-to-end T-P03 UI scrub latency benchmark (M1-08, P-06, NFR-P3, NFR-P6).

Measures full MainWindow -> MediaBridge -> WorkerSupervisor -> MediaWorker -> SHM
-> QImage ViewerWidget repaint latency across 1,000 scrub frames (500 sequential
drag + 500 random jumps) on C9 (1080p) and C10 (4K) under UIStallWatchdog.
"""

from __future__ import annotations

import logging
import math
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication
from tests.conftest import UIStallWatchdog

from vmt.app.main_window import MainWindow
from vmt.core.config import AppConfig
from vmt.core.workspace import WorkspaceManager

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("bench_tp03_e2e")

CLIPS: list[tuple[str, Path]] = [
    ("C9_1080p", Path(r"D:\Video Masking Project Downloads\footage\clips\C9_person_1080p.mp4")),
    ("C10_4K", Path(r"D:\Video Masking Project Downloads\footage\clips\C10_4k.mp4")),
]
TEMP_DATA_ROOT = Path(r"D:\Video Masking Project Downloads\temp\tp03_bench")


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


def _make_scrub_sequence(frame_count: int, n_seq: int = 500, n_rand: int = 500) -> list[int]:
    seq: list[int] = []
    idx = 0
    step = 1
    for _ in range(n_seq):
        seq.append(idx)
        if frame_count > 1:
            if idx + step >= frame_count or idx + step < 0:
                step = -step
            idx += step
    rng = random.Random(42)
    for _ in range(n_rand):
        cand = rng.randrange(frame_count)
        if seq and cand == seq[-1] and frame_count > 1:
            cand = (cand + 1) % frame_count
        seq.append(cand)
    return seq


def _wait_for_condition(
    app: QApplication,
    watchdog: UIStallWatchdog,
    predicate: object,
    timeout_s: float = 30.0,
) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        watchdog.heartbeat()
        app.processEvents(QEventLoop.ProcessEventsFlag.AllEvents, 5)
        if callable(predicate) and predicate():
            return True
        time.sleep(0.001)
    return False


def _bench_clip(app: QApplication, label: str, clip: Path) -> None:
    if not clip.exists():
        logger.info("SKIP %s (missing %s)", label, clip)
        return

    ws_root = TEMP_DATA_ROOT / label
    ws_root.mkdir(parents=True, exist_ok=True)
    ws = WorkspaceManager(data_root=ws_root)
    win = MainWindow(config=AppConfig(), workspace=ws, show_error_dialogs=False)
    win.show()
    app.processEvents()

    watchdog = UIStallWatchdog(warn_ms=50.0, violation_ms=100.0, poll_interval_sec=0.01)
    with watchdog:
        opened_flag = False
        failed_msg: str | None = None
        last_ready_idx = -1

        def _on_opened(_info: dict[str, object]) -> None:
            nonlocal opened_flag
            opened_flag = True

        def _on_failed(_title: str, msg: str) -> None:
            nonlocal failed_msg
            failed_msg = msg

        def _on_frame(idx: int, _img: object, _lat: float) -> None:
            nonlocal last_ready_idx
            last_ready_idx = idx

        win.media_bridge.clip_opened.connect(_on_opened)
        win.media_bridge.clip_open_failed.connect(_on_failed)
        win.media_bridge.frame_ready.connect(_on_frame)

        win.open_video(clip)
        ok = _wait_for_condition(
            app, watchdog, lambda: opened_flag or failed_msg is not None, timeout_s=60.0
        )
        if not ok or failed_msg is not None or win.current_source_info is None:
            raise RuntimeError(f"Failed to open {clip}: {failed_msg}")

        # Wait for initial frame 0
        _wait_for_condition(app, watchdog, lambda: last_ready_idx == 0, timeout_s=10.0)
        win.viewer_panel.repaint()

        def _is_frame_ready(target: int) -> bool:
            return last_ready_idx == target

        frame_count = int(win.current_source_info["frame_count"])
        # 3 warm-up scrubs discarded
        for w in range(min(3, frame_count)):
            last_ready_idx = -1
            win.timeline_bar.slider.setValue(w)
            _wait_for_condition(
                app, watchdog, lambda target=w: _is_frame_ready(target), timeout_s=5.0
            )
            win.viewer_panel.repaint()

        indices = _make_scrub_sequence(frame_count, 500, 500)
        e2e_ms: list[float] = []
        paint_ms: list[float] = []

        # Keep QTimer heartbeat alive during Qt loop
        hb_timer = QTimer()
        hb_timer.setInterval(10)
        hb_timer.timeout.connect(watchdog.heartbeat)
        hb_timer.start()

        try:
            for idx in indices:
                last_ready_idx = -1
                t0 = time.perf_counter()
                win.timeline_bar.slider.setValue(idx)
                got = _wait_for_condition(
                    app,
                    watchdog,
                    lambda target=idx: _is_frame_ready(target),
                    timeout_s=5.0,
                )
                if not got:
                    raise TimeoutError(f"Timed out waiting for frame {idx} on {label}")
                win.viewer_panel.repaint()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                e2e_ms.append(dt_ms)
                paint_ms.append(win.viewer_panel.last_paint_ms)
        finally:
            hb_timer.stop()
            win.close()
            app.processEvents()

    e2e_med = statistics.median(e2e_ms)
    e2e_p95 = _percentile(e2e_ms, 0.95)
    e2e_max = max(e2e_ms)
    p_med = statistics.median(paint_ms)
    p_p95 = _percentile(paint_ms, 0.95)
    logger.info(
        "%s (n=%d): e2e med=%.2fms p95=%.2fms max=%.2fms | "
        "QImage paint med=%.2fms p95=%.2fms | stalls>100ms=%d (warns>50ms=%d)",
        label,
        len(e2e_ms),
        e2e_med,
        e2e_p95,
        e2e_max,
        p_med,
        p_p95,
        len(watchdog.violations_ms),
        len(watchdog.warnings_ms),
    )


def main() -> None:
    app = QApplication.instance()
    if not isinstance(app, QApplication):
        app = QApplication([])
    TEMP_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        for label, clip in CLIPS:
            _bench_clip(app, label, clip)
    finally:
        shutil.rmtree(TEMP_DATA_ROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
