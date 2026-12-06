"""Standalone Qt viewer latency prototype: QImage paint vs QOpenGLWidget texture upload.

Implements PB-08 (P-06, R-03, NFR-P3, T-P03).
Measures frame upload + paint latency on synthetic 1280x720 RGB24 and RGBA32 frames
at 100% and 200% scaling (3 warm-up frames discarded, 120 measured frames per case).
"""

from __future__ import annotations

import argparse
import logging
import statistics
import subprocess
import sys
import time

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter, QPaintEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget

logger = logging.getLogger("bench_qt_viewer")

FRAME_W = 1280
FRAME_H = 720
WARMUP_FRAMES = 3
MEASURE_FRAMES = 120


def _percentile(sorted_vals: list[float], pct: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


class QImageCanvas(QWidget):
    """QWidget painting synthetic frames via QPainter.drawImage."""

    def __init__(self, width: int, height: int) -> None:
        super().__init__()
        self.setFixedSize(width, height)
        self._image: QImage | None = None

    def set_frame(self, image: QImage) -> None:
        self._image = image
        self.repaint()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        if self._image is None:
            return
        painter = QPainter(self)
        painter.drawImage(QRect(0, 0, self.width(), self.height()), self._image)
        painter.end()


class OpenGLCanvas(QOpenGLWidget):
    """QOpenGLWidget uploading synthetic frames via glTexImage2D/glTexSubImage2D."""

    def __init__(self, width: int, height: int) -> None:
        super().__init__()
        self.setFixedSize(width, height)
        self._frame: np.ndarray | None = None
        self._channels: int = 3
        self._tex_id: int = 0
        self._tex_allocated: bool = False
        self._tex_channels: int = 0

    def set_frame(self, frame: np.ndarray, channels: int) -> None:
        self._frame = frame
        self._channels = channels
        self.repaint()

    def initializeGL(self) -> None:  # noqa: N802
        gl = self.context().functions()
        self._tex_id = int(gl.glGenTextures(1))
        gl.glBindTexture(0x0DE1, self._tex_id)  # GL_TEXTURE_2D
        gl.glTexParameteri(0x0DE1, 0x2801, 0x2601)  # GL_TEXTURE_MIN_FILTER = GL_LINEAR
        gl.glTexParameteri(0x0DE1, 0x2800, 0x2601)  # GL_TEXTURE_MAG_FILTER = GL_LINEAR
        gl.glTexParameteri(0x0DE1, 0x2802, 0x812F)  # GL_TEXTURE_WRAP_S = GL_CLAMP_TO_EDGE
        gl.glTexParameteri(0x0DE1, 0x2803, 0x812F)  # GL_TEXTURE_WRAP_T = GL_CLAMP_TO_EDGE

    def paintGL(self) -> None:  # noqa: N802
        if self._frame is None:
            return
        gl = self.context().functions()
        gl.glViewport(0, 0, self.width(), self.height())
        gl.glBindTexture(0x0DE1, self._tex_id)
        gl_fmt = 0x1907 if self._channels == 3 else 0x1908  # GL_RGB / GL_RGBA
        gl.glPixelStorei(0x0CF5, 1)  # GL_UNPACK_ALIGNMENT = 1
        if not self._tex_allocated or self._tex_channels != self._channels:
            gl.glTexImage2D(
                0x0DE1,
                0,
                gl_fmt,
                FRAME_W,
                FRAME_H,
                0,
                gl_fmt,
                0x1401,  # GL_UNSIGNED_BYTE
                self._frame.tobytes(),
            )
            self._tex_allocated = True
            self._tex_channels = self._channels
        else:
            gl.glTexSubImage2D(
                0x0DE1,
                0,
                0,
                0,
                FRAME_W,
                FRAME_H,
                gl_fmt,
                0x1401,  # GL_UNSIGNED_BYTE
                self._frame.tobytes(),
            )
        gl.glFinish()


def _make_frames(channels: int, count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    base = rng.integers(0, 256, size=(FRAME_H, FRAME_W, channels), dtype=np.uint8)
    frames: list[np.ndarray] = []
    for i in range(count):
        arr = base.copy()
        arr[0:16, 0:16, 0] = (i * 17) % 256
        frames.append(np.ascontiguousarray(arr))
    return frames


def bench_qimage(app: QApplication, frames: list[np.ndarray], channels: int, scale: float) -> tuple[float, float]:
    w = int(FRAME_W * scale)
    h = int(FRAME_H * scale)
    widget = QImageCanvas(w, h)
    widget.setWindowFlag(Qt.WindowType.FramelessWindowHint)
    widget.show()
    app.processEvents()

    qfmt = QImage.Format.Format_RGB888 if channels == 3 else QImage.Format.Format_RGBA8888
    stride = FRAME_W * channels
    times_ms: list[float] = []
    for idx, frame in enumerate(frames):
        t0 = time.perf_counter()
        qimg = QImage(frame.data, FRAME_W, FRAME_H, stride, qfmt)
        widget.set_frame(qimg)
        app.processEvents()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= WARMUP_FRAMES:
            times_ms.append(elapsed_ms)

    widget.close()
    widget.deleteLater()
    app.processEvents()
    times_ms.sort()
    return statistics.median(times_ms), _percentile(times_ms, 95.0)


def bench_opengl(app: QApplication, frames: list[np.ndarray], channels: int, scale: float) -> tuple[float, float]:
    w = int(FRAME_W * scale)
    h = int(FRAME_H * scale)
    widget = OpenGLCanvas(w, h)
    widget.setWindowFlag(Qt.WindowType.FramelessWindowHint)
    widget.show()
    app.processEvents()

    times_ms: list[float] = []
    for idx, frame in enumerate(frames):
        t0 = time.perf_counter()
        widget.set_frame(frame, channels)
        app.processEvents()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if idx >= WARMUP_FRAMES:
            times_ms.append(elapsed_ms)

    widget.close()
    widget.deleteLater()
    app.processEvents()
    times_ms.sort()
    return statistics.median(times_ms), _percentile(times_ms, 95.0)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("qimage", "opengl"))
    parser.add_argument("--channels", type=int, choices=(3, 4))
    parser.add_argument("--scale", type=float)
    args = parser.parse_args()

    if args.mode and args.channels and args.scale:
        app = QApplication.instance() or QApplication(sys.argv)
        total = WARMUP_FRAMES + MEASURE_FRAMES
        frames = _make_frames(args.channels, total)
        label = "RGB24" if args.channels == 3 else "RGBA32"
        if args.mode == "qimage":
            med, p95 = bench_qimage(app, frames, args.channels, args.scale)
            logger.info("QImage     | %-6s | scale=%.0f%% | median=%.2f ms | p95=%.2f ms", label, args.scale * 100, med, p95)
        else:
            med, p95 = bench_opengl(app, frames, args.channels, args.scale)
            logger.info("QOpenGL    | %-6s | scale=%.0f%% | median=%.2f ms | p95=%.2f ms", label, args.scale * 100, med, p95)
        return 0

    for channels in (3, 4):
        for scale in (1.0, 2.0):
            for mode in ("qimage", "opengl"):
                res = subprocess.run(
                    [sys.executable, __file__, "--mode", mode, "--channels", str(channels), "--scale", str(scale)],
                    check=False,
                )
                if res.returncode != 0:
                    return res.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
