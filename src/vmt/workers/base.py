"""Base worker harness: binary stdio IPC loop, handshake, heartbeat, EOF exit (M0-05).

All worker logs go strictly to ``sys.stderr`` so ``sys.stdout.buffer`` remains
a clean 4-byte length-prefixed binary IPC channel (docs/04 §1).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from collections.abc import Callable
from typing import IO, Any

from vmt.core.errors import BadInputError, ErrorCode, VmtError, exception_to_vmt_error
from vmt.core.protocol import (
    Message,
    make_error,
    make_error_from_exception,
    make_event,
    make_result,
    read_message,
    write_message,
)

CommandHandler = Callable[[Message], dict[str, Any]]


def configure_worker_stderr_logging(role: str, level: int = logging.INFO) -> logging.Logger:
    """Route all worker logging strictly to stderr (never stdout)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(
        logging.Formatter(f"%(asctime)s | %(levelname)-8s | worker.{role} | %(message)s")
    )
    root.setLevel(level)
    root.addHandler(stderr_handler)
    return logging.getLogger(f"vmt.workers.{role}")


class WorkerBase:
    """Base class for out-of-process application workers."""

    role: str = "base"

    def __init__(
        self,
        *,
        stdin: IO[bytes] | None = None,
        stdout: IO[bytes] | None = None,
    ) -> None:
        self._stdin: IO[bytes] = stdin if stdin is not None else sys.stdin.buffer
        if stdout is not None:
            self._stdout: IO[bytes] = stdout
        else:
            self._stdout = sys.stdout.buffer
            # Redirect Python-level sys.stdout (e.g. third-party print/tqdm) to stderr
            # so binary IPC framing on self._stdout is never corrupted (docs/04 §1).
            sys.stdout = sys.stderr
        self._write_lock = threading.Lock()
        self._stop = False
        self._handlers: dict[str, CommandHandler] = {
            "sys.handshake": self._handle_handshake,
            "sys.heartbeat": self._handle_heartbeat,
            "sys.shutdown": self._handle_shutdown,
        }
        self._logger = logging.getLogger(f"vmt.workers.{self.role}")

    def register(self, name: str, handler: CommandHandler) -> None:
        """Register a command handler by protocol message name."""
        self._handlers[name] = handler

    def send(self, msg: Message) -> None:
        """Write a framed IPC message to stdout safely."""
        with self._write_lock:
            write_message(self._stdout, msg)

    def emit_event(self, name: str, payload: dict[str, Any] | None = None) -> None:
        """Send an unsolicited event message."""
        self.send(make_event(name, payload))

    def _handle_handshake(self, _msg: Message) -> dict[str, Any]:
        return {"role": self.role, "pid": os.getpid(), "v": 1}

    def _handle_heartbeat(self, _msg: Message) -> dict[str, Any]:
        return {"ok": True, "pid": os.getpid()}

    def _handle_shutdown(self, _msg: Message) -> dict[str, Any]:
        self._stop = True
        return {"ok": True}

    def run(self) -> int:
        """Run the blocking command loop until stdin EOF or ``sys.shutdown``."""
        self._logger.info("Worker %s started (pid=%d)", self.role, os.getpid())
        try:
            while not self._stop:
                try:
                    msg = read_message(self._stdin)
                except BadInputError as exc:
                    self._logger.warning("Malformed IPC message: %s", exc.detail)
                    self.send(make_error_from_exception("sys.protocol", None, exc))
                    break
                if msg is None:
                    self._logger.info("stdin closed; exiting worker %s cleanly", self.role)
                    break

                handler = self._handlers.get(msg.name)
                if handler is None:
                    self.send(
                        make_error(
                            msg.name,
                            msg.id,
                            ErrorCode.E_BAD_INPUT,
                            f"Unknown command: {msg.name}",
                        )
                    )
                    continue

                try:
                    result_payload = handler(msg)
                except VmtError as exc:
                    self.send(make_error_from_exception(msg.name, msg.id, exc))
                except Exception as exc:
                    self._logger.exception("Unhandled error in %s", msg.name)
                    vmt_err = exception_to_vmt_error(exc)
                    self.send(make_error_from_exception(msg.name, msg.id, vmt_err))
                else:
                    self.send(make_result(msg.name, msg.id, result_payload))
        finally:
            self.on_shutdown()
            self._logger.info("Worker %s stopped", self.role)
        return 0

    def on_shutdown(self) -> None:
        """Hook for subclasses to release resources on exit."""
