"""Base worker harness: binary stdio IPC loop, handshake, heartbeat, EOF exit (M0-05).

All worker logs go strictly to ``sys.stderr`` so ``sys.stdout.buffer`` remains
a clean 4-byte length-prefixed binary IPC channel (docs/04 §1).
"""

from __future__ import annotations

import logging
import math
import os
import queue
import sys
import threading
from collections.abc import Callable
from typing import IO, Any, TypeVar

from stridit.core.errors import BadInputError, ErrorCode, VmtError, exception_to_vmt_error
from stridit.core.protocol import (
    Message,
    make_error,
    make_error_from_exception,
    make_event,
    make_result,
    read_message,
    write_message,
)

CommandHandler = Callable[[Message], dict[str, Any]]
_TShmCmd = TypeVar("_TShmCmd")


def percentile(values: list[float], pct: float) -> float:
    """Return the nearest-rank percentile of ``values`` (0.0 when empty)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(pct * len(ordered))) - 1))
    return ordered[idx]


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
    return logging.getLogger(f"stridit.workers.{role}")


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
        self._logger = logging.getLogger(f"stridit.workers.{self.role}")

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

    def run_threaded_matte_loop(
        self,
        *,
        reader_thread_name: str,
        cancel_events: tuple[threading.Event, ...],
        matte_cancel_event: threading.Event,
        validate_shm_cmd: Callable[[Message], _TShmCmd],
        run_shm_sync: Callable[[_TShmCmd, bool], None],
        track_cancel_event: threading.Event | None = None,
    ) -> int:
        """Run the IPC reader on a daemon thread while executing CUDA work on the main thread.

        Fast-paths ``matte.cancel``, ``track.cancel``, ``sys.heartbeat``, and ``sys.shutdown``
        on the reader thread; queues all other commands for sequential main-thread dispatch.
        A monotonic ``cancel_seq`` prevents a cancel-before-dispatch race on
        ``matte.run_chunk_shm``.
        """
        self._logger.info("Worker %s started (pid=%d)", self.role, os.getpid())
        cmd_queue: queue.Queue[tuple[Message, int] | None] = queue.Queue()
        seq_lock = threading.Lock()
        cancel_seq = 0

        def _set_all_cancels() -> None:
            for ev in cancel_events:
                ev.set()

        def _safe_send(reply: Message) -> bool:
            try:
                self.send(reply)
            except (BrokenPipeError, OSError):
                self._stop = True
                _set_all_cancels()
                return False
            return True

        def _reader() -> None:
            nonlocal cancel_seq
            try:
                while not self._stop:
                    try:
                        msg = read_message(self._stdin)
                    except BadInputError as exc:
                        self._logger.warning("Malformed IPC message: %s", exc.detail)
                        _safe_send(make_error_from_exception("sys.protocol", None, exc))
                        break
                    if msg is None:
                        self._logger.info("stdin closed; exiting worker %s cleanly", self.role)
                        self._stop = True
                        _set_all_cancels()
                        break
                    if msg.name == "matte.cancel":
                        with seq_lock:
                            cancel_seq += 1
                            matte_cancel_event.set()
                        if not _safe_send(make_result(msg.name, msg.id, {"cancelled": True})):
                            break
                        continue
                    if msg.name == "track.cancel" and track_cancel_event is not None:
                        track_cancel_event.set()
                        if not _safe_send(make_result(msg.name, msg.id, {"cancelled": True})):
                            break
                        continue
                    if msg.name == "sys.heartbeat":
                        if not _safe_send(
                            make_result(msg.name, msg.id, {"ok": True, "pid": os.getpid()})
                        ):
                            break
                        continue
                    if msg.name == "sys.shutdown":
                        _set_all_cancels()
                        self._stop = True
                        _safe_send(make_result(msg.name, msg.id, {"ok": True}))
                        break
                    if msg.name == "matte.run_chunk_shm":
                        with seq_lock:
                            snap_seq = cancel_seq
                        cmd_queue.put((msg, snap_seq))
                    else:
                        cmd_queue.put((msg, 0))
            finally:
                cmd_queue.put(None)

        reader_thread = threading.Thread(target=_reader, name=reader_thread_name, daemon=True)
        reader_thread.start()

        try:
            while True:
                item = cmd_queue.get()
                if item is None or self._stop:
                    break
                msg, enqueued_seq = item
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

                if msg.name == "matte.run_chunk_shm":
                    try:
                        shm_cmd = validate_shm_cmd(msg)
                    except VmtError as exc:
                        self.send(make_error_from_exception(msg.name, msg.id, exc))
                        continue
                    except Exception as exc:
                        self._logger.exception("Unhandled error in %s", msg.name)
                        self.send(
                            make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                        )
                        continue
                    self.send(
                        make_result(
                            msg.name,
                            msg.id,
                            {
                                "started": True,
                                "out_shm": getattr(shm_cmd, "out_shm", ""),
                                "count": getattr(shm_cmd, "count", 0),
                            },
                        )
                    )
                    with seq_lock:
                        should_clear = cancel_seq == enqueued_seq
                    run_shm_sync(shm_cmd, should_clear)
                    continue

                try:
                    result_payload = handler(msg)
                except VmtError as exc:
                    self.send(make_error_from_exception(msg.name, msg.id, exc))
                except Exception as exc:
                    self._logger.exception("Unhandled error in %s", msg.name)
                    self.send(
                        make_error_from_exception(msg.name, msg.id, exception_to_vmt_error(exc))
                    )
                else:
                    self.send(make_result(msg.name, msg.id, result_payload))
        finally:
            self.on_shutdown()
            self._logger.info("Worker %s stopped", self.role)
        return 0

    def on_shutdown(self) -> None:
        """Hook for subclasses to release resources on exit."""
