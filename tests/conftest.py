"""Shared pytest fixtures for StridIt unit and integration tests.

Satisfies M0-13 (isolated STRIDIT_DATA_DIR, synthetic FFmpeg clip generator,
subprocess kill hook, and UI-stall watchdog helper).
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from stridit.core import paths as _stridit_paths
from stridit.core.identity import DATA_DIR_ENV_VAR

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

logger = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def _isolate_test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate every test from the host STRIDIT_DATA_DIR and live Windows registry."""
    isolated = tmp_path / "_isolated_data"
    isolated.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(isolated))

    def _noop_reg_writer(_subkey: str, _values: dict[str, str | None]) -> bool:
        return False

    monkeypatch.setattr(_stridit_paths, "_default_winreg_writer", _noop_reg_writer)


@pytest.fixture
def stridit_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provide an isolated runtime data root via STRIDIT_DATA_DIR."""
    data_dir = tmp_path / "stridit_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(DATA_DIR_ENV_VAR, str(data_dir))
    return data_dir


def _generate_synthetic_mp4(
    out_path: Path,
    *,
    width: int = 320,
    height: int = 180,
    fps: int = 24,
    duration_sec: float = 1.0,
    rotation_deg: int | None = None,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg not found on PATH; source scripts/dev_env.ps1")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
    ]
    if rotation_deg is None:
        cmd.append(str(out_path))
        subprocess.run(cmd, check=True)
        return out_path

    # FFmpeg 7+ requires -display_rotation as a real-file input option when remuxing
    # to emit a Display Matrix side-data tag (lavfi inputs ignore it).
    raw_path = out_path.with_name(f"{out_path.stem}_raw{out_path.suffix}")
    cmd.append(str(raw_path))
    subprocess.run(cmd, check=True)
    remux_cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-display_rotation",
        str(rotation_deg),
        "-i",
        str(raw_path),
        "-c",
        "copy",
        str(out_path),
    ]
    res = subprocess.run(remux_cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        fallback_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_path),
            "-c",
            "copy",
            "-metadata:s:v:0",
            f"rotate={rotation_deg}",
            str(out_path),
        ]
        subprocess.run(fallback_cmd, check=True)
    with contextlib.suppress(OSError):
        raw_path.unlink()
    return out_path


@pytest.fixture(scope="session")
def synthetic_mp4_session(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped 60-frame synthetic H.264 clip for fixture-free CI decoder tests."""
    out = tmp_path_factory.mktemp("synth_clips") / "synth_60f.mp4"
    return _generate_synthetic_mp4(out, width=320, height=180, fps=24, duration_sec=2.5)


@pytest.fixture(scope="session")
def synthetic_rot90_mp4_session(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped 12-frame rotated (90 deg) synthetic H.264 clip for CI decoder tests."""
    out = tmp_path_factory.mktemp("synth_rot") / "synth_rot90.mp4"
    return _generate_synthetic_mp4(
        out, width=320, height=180, fps=24, duration_sec=0.5, rotation_deg=90
    )


@pytest.fixture
def synthetic_clip_factory(
    tmp_path: Path,
) -> Callable[..., Path]:
    """Return a factory that generates small synthetic MP4 clips via FFmpeg."""

    def _create_clip(
        name: str = "synthetic.mp4",
        *,
        width: int = 320,
        height: int = 180,
        fps: int = 24,
        duration_sec: float = 1.0,
    ) -> Path:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            pytest.skip("ffmpeg not found on PATH; source scripts/dev_env.ps1")
        out_path = tmp_path / name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            str(out_path),
        ]
        subprocess.run(cmd, check=True)
        return out_path

    return _create_clip


def kill_process_tree(pid: int, timeout_sec: float = 5.0) -> None:
    """Force-kill a process tree on Windows using taskkill /F /T (fallback TerminateProcess)."""
    try:
        res = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            check=False,
            capture_output=True,
            timeout=timeout_sec,
        )
        if res.returncode == 0:
            return
    except (OSError, subprocess.SubprocessError):
        pass
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM)


@pytest.fixture
def kill_process() -> Callable[[int], None]:
    """Return a helper that force-kills a subprocess tree by PID."""
    return kill_process_tree


@dataclass
class UIStallWatchdog:
    """Background watchdog that detects UI/main-thread stalls (NFR-P6, T-U01).

    Logs any stall > warn_ms (default 50 ms) and records a violation for any
    stall > violation_ms (default 100 ms).
    """

    warn_ms: float = 50.0
    violation_ms: float = 100.0
    poll_interval_sec: float = 0.01
    warnings_ms: list[float] = field(default_factory=list)
    violations_ms: list[float] = field(default_factory=list)
    _last_heartbeat: float = field(default_factory=time.perf_counter, init=False)
    _stop_event: threading.Event = field(default_factory=threading.Event, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)

    def heartbeat(self) -> None:
        """Record a heartbeat from the monitored thread."""
        now = time.perf_counter()
        with self._lock:
            self._last_heartbeat = now

    def _run(self) -> None:
        recorded_for_current_stall = False
        warned_for_current_stall = False
        last_seen_hb = self._last_heartbeat
        while not self._stop_event.wait(self.poll_interval_sec):
            with self._lock:
                hb = self._last_heartbeat
            if hb != last_seen_hb:
                last_seen_hb = hb
                recorded_for_current_stall = False
                warned_for_current_stall = False
            elapsed_ms = (time.perf_counter() - hb) * 1000.0
            if elapsed_ms > self.warn_ms and not warned_for_current_stall:
                warned_for_current_stall = True
                self.warnings_ms.append(elapsed_ms)
                logger.warning("UI stall warning: %.1f ms", elapsed_ms)
            if elapsed_ms > self.violation_ms and not recorded_for_current_stall:
                recorded_for_current_stall = True
                self.violations_ms.append(elapsed_ms)
                logger.error("UI stall violation: %.1f ms", elapsed_ms)

    def start(self) -> None:
        """Start the watchdog thread."""
        self.heartbeat()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="ui-stall-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the watchdog thread cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> UIStallWatchdog:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()


@pytest.fixture
def ui_stall_watchdog() -> Generator[UIStallWatchdog, None, None]:
    """Provide a started UIStallWatchdog that stops cleanly on teardown."""
    watchdog = UIStallWatchdog()
    with watchdog:
        yield watchdog
