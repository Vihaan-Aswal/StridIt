"""Windows SHM slot-pool & supervisor concurrency soak tests (v1.2.0 C3)."""

from __future__ import annotations

import threading
import time

import pytest

from stridit.core.errors import BadInputError
from stridit.core.shm import (
    FrameDescriptor,
    ShmBackpressureError,
    ShmSenderChannel,
    open_shm_frame,
)
from stridit.core.supervisor import WorkerSupervisor


def test_frame_descriptor_rejects_bool_dimensions() -> None:
    for bad_key in ("w", "h", "stride"):
        payload: dict[str, object] = {
            "shm": "test_blk",
            "w": 16,
            "h": 16,
            "fmt": "gray8",
            "stride": 16,
        }
        payload[bad_key] = True
        with pytest.raises(BadInputError):
            FrameDescriptor.from_dict(payload)


def test_shm_slot_pool_rapid_send_slow_reader_and_double_ack() -> None:
    w, h = 640, 360
    stride = w * 3
    nbytes = stride * h
    errors: list[BaseException] = []
    received = 0
    seen_slots: set[str] = set()

    with ShmSenderChannel("soak1", "tx", max_unacked=4) as chan:
        # Double-ack & unknown-ack must be safe no-ops
        assert chan.ack("nonexistent_slot") is False

        in_flight: list[tuple[FrameDescriptor, int]] = []
        cv = threading.Condition()
        done_sending = False

        def _slow_reader() -> None:
            nonlocal received
            while True:
                with cv:
                    while not in_flight and not done_sending:
                        cv.wait(timeout=0.1)
                    if not in_flight and done_sending:
                        return
                    desc, tag = in_flight.pop(0)
                try:
                    with open_shm_frame(desc) as view:
                        assert len(view) == nbytes
                        assert view[0] == tag % 256
                        assert view[-1] == (tag * 3) % 256
                    # Simulate slow consumer
                    time.sleep(0.002)
                    assert chan.ack(desc.shm) is True
                    # Double-ack must return False without releasing another lease
                    assert chan.ack(desc.shm) is False
                    received += 1
                except BaseException as exc:
                    errors.append(exc)
                    return

        reader = threading.Thread(target=_slow_reader, daemon=True)
        reader.start()

        for i in range(40):
            buf = bytearray(nbytes)
            buf[0] = i % 256
            buf[-1] = (i * 3) % 256
            desc = chan.send_frame(buf, w=w, h=h, fmt="rgb24", stride=stride, timeout_sec=5.0)
            seen_slots.add(desc.shm)
            with cv:
                in_flight.append((desc, i))
                cv.notify()

        with cv:
            done_sending = True
            cv.notify_all()
        reader.join(timeout=10.0)

        assert not errors, f"Reader errors: {errors}"
        assert received == 40
        assert chan.unacked_count == 0
        # Slot pool should stay strictly bounded to max_unacked=4 distinct blocks
        assert len(seen_slots) <= 4

        # Sending beyond max_unacked without ack raises ShmBackpressureError
        payload = bytes(nbytes)
        for _ in range(4):
            chan.send_frame(payload, w=w, h=h, fmt="rgb24", stride=stride, timeout_sec=0.0)
        with pytest.raises(ShmBackpressureError):
            chan.send_frame(payload, w=w, h=h, fmt="rgb24", stride=stride, timeout_sec=0.0)


def test_shm_slot_pool_handles_size_growth_cleanly() -> None:
    with ShmSenderChannel("soak2", "tx", max_unacked=2) as chan:
        small = bytes(64 * 64)
        d1 = chan.send_frame(small, w=64, h=64, fmt="gray8")
        with open_shm_frame(d1) as view:
            assert len(view) == len(small)
        assert chan.ack(d1.shm) is True

        large = b"\x7f" * (256 * 256 * 3)
        d2 = chan.send_frame(large, w=256, h=256, fmt="rgb24")
        with open_shm_frame(d2) as view:
            assert len(view) == len(large)
            assert view[0] == 0x7F
            assert view[-1] == 0x7F
        assert chan.ack(d2.shm) is True


def test_supervisor_concurrent_start_ping_and_shutdown() -> None:
    sup = WorkerSupervisor()
    try:
        sup.start_worker("echo", handshake_timeout=10.0)
        sup.start_worker("media", handshake_timeout=10.0)
        sup.start_worker("export", handshake_timeout=10.0)
        assert sup.is_running("echo")
        assert sup.is_running("media")
        assert sup.is_running("export")

        # Concurrent pings across workers
        futs = [
            sup.send_command("echo", "sys.heartbeat", {}),
            sup.send_command("media", "sys.heartbeat", {}),
            sup.send_command("export", "sys.heartbeat", {}),
        ]
        for fut in futs:
            assert fut.result(timeout=5.0).payload["ok"] is True

        sup.shutdown_all()
        assert not sup.is_running("echo")
        assert not sup.is_running("media")
        assert not sup.is_running("export")
    finally:
        sup.shutdown_all()
