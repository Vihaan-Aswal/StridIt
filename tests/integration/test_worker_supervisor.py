"""Integration tests for M0-05 echo worker, M0-06 1000-frame SHM, and M0-07 supervisor."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import psutil  # type: ignore[import-untyped]
import pytest

from stridit.core.errors import BadInputError
from stridit.core.protocol import Message
from stridit.core.shm import ShmSenderChannel
from stridit.core.supervisor import (
    GpuWorkerConflictError,
    RestartLimitExceededError,
    WorkerSupervisor,
)

pytestmark = [pytest.mark.gpu, pytest.mark.xdist_group("gpu")]


def test_m0_05_echo_worker_handshake_ping_unknown_and_clean_exit() -> None:
    with WorkerSupervisor() as sup:
        hs = sup.start_worker("echo")
        assert hs["role"] == "echo"
        pid = sup.get_pid("echo")
        assert pid is not None

        # Round-trip ping
        res = sup.send_command("echo", "echo.ping", {"hello": "world"}).result(timeout=3.0)
        assert res.payload == {"hello": "world"}

        # Heartbeat
        hb = sup.send_command("echo", "sys.heartbeat", {}).result(timeout=3.0)
        assert hb.payload["ok"] is True

        # Unknown command returns E_BAD_INPUT
        with pytest.raises(BadInputError, match="Unknown command"):
            sup.send_command("echo", "does.not.exist", {}).result(timeout=3.0)

    # Closing supervisor leaves zero orphan worker processes
    assert not psutil.pid_exists(pid)


def test_m0_05_and_m0_07_killed_worker_detected_within_2s(
    kill_process: Callable[[int], None],
) -> None:
    crash_event = threading.Event()
    received: list[Message] = []

    def on_event(role: str, msg: Message) -> None:
        if msg.name == "worker.crashed":
            received.append(msg)
            crash_event.set()

    with WorkerSupervisor(on_event=on_event) as sup:
        sup.start_worker("echo")
        pid = sup.get_pid("echo")
        assert pid is not None

        t0 = time.perf_counter()
        kill_process(pid)
        assert crash_event.wait(timeout=2.0), "Crash not detected within 2 s (NFR-R1)"
        elapsed = time.perf_counter() - t0
        assert elapsed <= 2.0
        assert received[0].payload["role"] == "echo"
        assert "stopped unexpectedly" in received[0].payload["message"]


def test_m0_06_1000_frames_over_shm_with_zero_leaks() -> None:
    """Pass 1000 frames between parent and echo worker via SHM with zero leaked blocks."""
    w, h = 32, 18
    nbytes = w * h * 3

    with WorkerSupervisor() as sup, ShmSenderChannel("sess1000", "media") as chan:
        sup.start_worker("echo")
        for i in range(1000):
            frame_bytes = bytes([i % 256]) * nbytes
            desc = chan.send_frame(frame_bytes, w=w, h=h, fmt="rgb24")
            res = sup.send_command("echo", "echo.shm_frame", {"frame": desc.to_dict()}).result(
                timeout=5.0
            )
            assert res.payload["ack"] == desc.shm
            assert res.payload["nbytes"] == nbytes
            assert chan.ack(desc.shm) is True
        assert chan.unacked_count == 0


def test_m0_07_gpu_worker_mutual_exclusion_and_restart_limit() -> None:
    with WorkerSupervisor(max_restarts=1) as sup:
        sup.start_worker("tracker")
        assert sup.active_gpu_role() == "tracker"

        # Starting matting while tracker is running must be rejected (D-07)
        with pytest.raises(GpuWorkerConflictError):
            sup.start_worker("matting")

        sup.stop_worker("tracker")
        assert sup.active_gpu_role() is None

        # Now matting can start
        sup.start_worker("matting")
        assert sup.active_gpu_role() == "matting"
        sup.stop_worker("matting")

        # Restart limit enforcement (max_restarts=1)
        sup.start_worker("echo", is_restart=True)
        sup.stop_worker("echo")
        with pytest.raises(RestartLimitExceededError):
            sup.start_worker("echo", is_restart=True)
