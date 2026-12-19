"""Unit tests for M0-06 shared-memory transport and 4-block back-pressure cap."""

from __future__ import annotations

import pytest

from stridit.core.shm import (
    MAX_UNACKED_BLOCKS,
    FrameDescriptor,
    ShmBackpressureError,
    ShmSenderChannel,
    read_shm_frame,
)


def test_shm_send_read_ack_lifecycle() -> None:
    payload = bytes(range(64))
    with ShmSenderChannel("s01", "media") as chan:
        desc = chan.send_frame(payload, w=8, h=8, fmt="gray8")
        assert chan.unacked_count == 1
        assert FrameDescriptor.from_dict(desc.to_dict()) == desc

        received = read_shm_frame(desc)
        assert received == payload

        assert chan.ack(desc.shm) is True
        assert chan.unacked_count == 0
        # Double-ack returns False cleanly
        assert chan.ack(desc.shm) is False


def test_shm_backpressure_enforces_4_block_cap() -> None:
    payload = b"\xab" * 16
    with ShmSenderChannel("s02", "media") as chan:
        descs = [chan.send_frame(payload, w=4, h=4, fmt="gray8") for _ in range(MAX_UNACKED_BLOCKS)]
        assert chan.unacked_count == 4

        with pytest.raises(ShmBackpressureError):
            chan.send_frame(payload, w=4, h=4, fmt="gray8")

        # Acking one frees a slot immediately
        assert chan.ack(descs[0].shm) is True
        descs.append(chan.send_frame(payload, w=4, h=4, fmt="gray8"))
        assert chan.unacked_count == 4
    # Context manager close unlinks remaining blocks
    assert chan.unacked_count == 0
