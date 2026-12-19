"""Unit tests for M0-04 IPC protocol framing, versioning, and error handling."""

from __future__ import annotations

import io
import json
import struct

import pytest

from stridit.core.errors import BadInputError, ErrorCode
from stridit.core.protocol import (
    MAX_MESSAGE_BYTES,
    decode_message_bytes,
    encode_message,
    make_command,
    make_error,
    make_event,
    make_result,
    read_message,
    write_message,
)


def test_round_trip_cmd_res_evt_err() -> None:
    buf = io.BytesIO()
    cmd = make_command("echo.ping", {"x": 42})
    res = make_result("echo.ping", cmd.id, {"x": 42})
    evt = make_event("progress", {"done": 5, "total": 10})
    err = make_error("unknown.op", cmd.id, ErrorCode.E_BAD_INPUT, "Unknown command")

    for msg in (cmd, res, evt, err):
        write_message(buf, msg)

    buf.seek(0)
    assert read_message(buf) == cmd
    assert read_message(buf) == res
    assert read_message(buf) == evt
    assert read_message(buf) == err
    assert read_message(buf) is None  # clean EOF


def test_unknown_fields_are_ignored() -> None:
    raw = json.dumps(
        {
            "v": 1,
            "id": "abc123",
            "kind": "cmd",
            "name": "echo.ping",
            "payload": {"ok": True},
            "future_field": "ignored",
        }
    ).encode("utf-8")
    msg = decode_message_bytes(raw)
    assert msg.name == "echo.ping"
    assert msg.payload == {"ok": True}


def test_oversize_message_rejected_on_encode_and_read() -> None:
    huge = make_command("echo.ping", {"blob": "A" * (MAX_MESSAGE_BYTES + 10)})
    with pytest.raises(BadInputError, match="exceeds"):
        encode_message(huge)

    oversize_header = struct.pack("<I", MAX_MESSAGE_BYTES + 1)
    with pytest.raises(BadInputError, match="Oversize"):
        read_message(io.BytesIO(oversize_header))


def test_malformed_and_truncated_frames_rejected() -> None:
    # Truncated header
    with pytest.raises(BadInputError, match="Truncated"):
        read_message(io.BytesIO(b"\x04\x00"))

    # Truncated payload
    with pytest.raises(BadInputError, match="Truncated"):
        read_message(io.BytesIO(struct.pack("<I", 20) + b'{"v":1}'))

    # Invalid JSON
    bad_body = b"{not json"
    with pytest.raises(BadInputError, match="Malformed"):
        read_message(io.BytesIO(struct.pack("<I", len(bad_body)) + bad_body))

    # Wrong version
    wrong_v = json.dumps({"v": 2, "id": "1", "kind": "cmd", "name": "a", "payload": {}}).encode()
    with pytest.raises(BadInputError, match="Unsupported protocol version"):
        decode_message_bytes(wrong_v)
