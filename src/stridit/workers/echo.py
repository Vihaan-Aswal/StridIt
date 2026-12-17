"""Echo worker for M0-05 harness, M0-06 SHM, and M0-07 supervisor testing."""

from __future__ import annotations

from typing import Any

from stridit.core.errors import BadInputError
from stridit.core.protocol import Message
from stridit.core.shm import FrameDescriptor, read_shm_frame
from stridit.workers.base import WorkerBase


class EchoWorker(WorkerBase):
    """Lightweight worker that echoes payloads and validates SHM frame handoffs."""

    role = "echo"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.register("echo.ping", self._handle_ping)
        self.register("echo.shm_frame", self._handle_shm_frame)

    def _handle_ping(self, msg: Message) -> dict[str, Any]:
        return dict(msg.payload)

    def _handle_shm_frame(self, msg: Message) -> dict[str, Any]:
        raw_desc = msg.payload.get("frame")
        if not isinstance(raw_desc, dict):
            raise BadInputError("echo.shm_frame requires a 'frame' descriptor dict")
        desc = FrameDescriptor.from_dict(raw_desc)
        data = read_shm_frame(desc)
        return {
            "ack": desc.shm,
            "nbytes": len(data),
            "checksum": sum(data) & 0xFFFFFFFF,
        }
