"""IPC message protocol: framing, envelope, versioning, and errors (M0-04, docs/04 §1).

Framing: 4-byte unsigned little-endian length prefix followed by a UTF-8 JSON
object (maximum 1 MiB). Every envelope carries ``"v": 1``; unknown top-level
fields are ignored on decode.
"""

from __future__ import annotations

import itertools
import json
import struct
from dataclasses import dataclass, field
from typing import IO, Any, Literal

from stridit.core.errors import BadInputError, ErrorCode, VmtError

PROTOCOL_VERSION = 1
MAX_MESSAGE_BYTES = 1024 * 1024  # 1 MiB (docs/04 §1)
_HEADER_STRUCT = struct.Struct("<I")
_MSG_SEQ = itertools.count(1)


def _next_msg_id() -> str:
    return f"m{next(_MSG_SEQ):x}"


MessageKind = Literal["cmd", "res", "evt", "err"]
VALID_KINDS = frozenset({"cmd", "res", "evt", "err"})


@dataclass(frozen=True, slots=True)
class Message:
    """Protocol v1 envelope."""

    kind: MessageKind
    name: str
    payload: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=_next_msg_id)
    reply_to: str | None = None
    v: int = PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "v": self.v,
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "payload": self.payload,
        }
        if self.reply_to is not None:
            data["reply_to"] = self.reply_to
        return data


def make_command(
    name: str, payload: dict[str, Any] | None = None, *, msg_id: str | None = None
) -> Message:
    return Message(
        kind="cmd",
        name=name,
        payload=dict(payload) if payload is not None else {},
        id=msg_id or _next_msg_id(),
    )


def make_result(
    name: str,
    reply_to: str,
    payload: dict[str, Any] | None = None,
) -> Message:
    return Message(
        kind="res",
        name=name,
        reply_to=reply_to,
        payload=dict(payload) if payload is not None else {},
    )


def make_event(name: str, payload: dict[str, Any] | None = None) -> Message:
    return Message(
        kind="evt",
        name=name,
        payload=dict(payload) if payload is not None else {},
    )


def make_error(
    name: str,
    reply_to: str | None,
    code: ErrorCode | str,
    detail: str,
    *,
    context: dict[str, Any] | None = None,
) -> Message:
    err_code = code.value if isinstance(code, ErrorCode) else str(code)
    payload: dict[str, Any] = {"code": err_code, "detail": detail}
    if context:
        payload["context"] = dict(context)
    return Message(kind="err", name=name, reply_to=reply_to, payload=payload)


def make_error_from_exception(name: str, reply_to: str | None, err: VmtError) -> Message:
    return make_error(name, reply_to, err.code, err.detail, context=err.context)


def encode_message(msg: Message) -> bytes:
    """Serialize ``msg`` as a 4-byte LE length-prefixed UTF-8 JSON frame."""
    body = json.dumps(msg.to_dict(), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(body) > MAX_MESSAGE_BYTES:
        raise BadInputError(f"Message exceeds {MAX_MESSAGE_BYTES} byte limit ({len(body)} bytes)")
    return _HEADER_STRUCT.pack(len(body)) + body


def decode_message_bytes(body: bytes) -> Message:
    """Decode raw UTF-8 JSON bytes into a validated ``Message`` (ignoring unknown fields)."""
    if len(body) > MAX_MESSAGE_BYTES:
        raise BadInputError(f"Message exceeds {MAX_MESSAGE_BYTES} byte limit ({len(body)} bytes)")
    try:
        raw = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadInputError(f"Malformed JSON frame: {exc}") from exc

    if not isinstance(raw, dict):
        raise BadInputError("IPC message must be a JSON object")

    version = raw.get("v")
    if version != PROTOCOL_VERSION:
        raise BadInputError(f"Unsupported protocol version: {version!r}")

    kind = raw.get("kind")
    if not isinstance(kind, str) or kind not in VALID_KINDS:
        raise BadInputError(f"Invalid message kind: {kind!r}")

    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise BadInputError(f"Invalid message name: {name!r}")

    msg_id = raw.get("id")
    if not isinstance(msg_id, str) or not msg_id:
        raise BadInputError(f"Invalid message id: {msg_id!r}")

    reply_to = raw.get("reply_to")
    if reply_to is not None and not isinstance(reply_to, str):
        raise BadInputError(f"Invalid reply_to: {reply_to!r}")

    payload = raw.get("payload", {})
    if not isinstance(payload, dict):
        raise BadInputError("Message payload must be a JSON object")

    return Message(
        kind=kind,  # type: ignore[arg-type]
        name=name,
        payload=payload,
        id=msg_id,
        reply_to=reply_to,
        v=PROTOCOL_VERSION,
    )


def _read_exact(stream: IO[bytes], n: int) -> bytes:
    """Read exactly ``n`` bytes from a binary stream, returning b'' on clean EOF at byte 0."""
    first = stream.read(n)
    if not first:
        return b""
    if len(first) == n:
        return first
    chunks: list[bytes] = [first]
    remaining = n - len(first)
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise BadInputError(f"Truncated IPC frame: expected {n} bytes, got {n - remaining}")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_message(stream: IO[bytes]) -> Message | None:
    """Read one framed ``Message`` from a raw binary stream; return None on clean EOF."""
    header = _read_exact(stream, _HEADER_STRUCT.size)
    if not header:
        return None
    (length,) = _HEADER_STRUCT.unpack(header)
    if length == 0:
        raise BadInputError("Empty IPC frame (length 0)")
    if length > MAX_MESSAGE_BYTES:
        raise BadInputError(f"Oversize IPC frame: {length} bytes > {MAX_MESSAGE_BYTES}")
    body = _read_exact(stream, length)
    if len(body) != length:
        raise BadInputError(f"Truncated IPC payload: expected {length} bytes, got {len(body)}")
    return decode_message_bytes(body)


def write_message(stream: IO[bytes], msg: Message) -> None:
    """Write one framed ``Message`` to a raw binary stream and flush."""
    frame = encode_message(msg)
    stream.write(frame)
    stream.flush()
