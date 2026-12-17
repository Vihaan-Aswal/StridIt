"""Asynchronous worker supervisor with GPU mutual exclusion (M0-07, docs/03 §3, D-07).

Manages out-of-process worker lifecycles without blocking the caller/UI thread
(NFR-P6), translates unexpected worker exits into user-visible crash events
within <= 2 s (NFR-R1), enforces restart limits, pins GPU roles to the NVIDIA
GPU via ``hardware.worker_gpu_env()`` (FR-Y10), and guarantees at most one GPU
worker (``tracker`` or ``matting``) runs at any time (D-07).
"""

from __future__ import annotations

import contextlib
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from typing import Any

from stridit.core.errors import (
    BadInputError,
    CancelledError,
    InternalError,
    MessageKey,
    VmtError,
    error_from_code,
    format_user_message,
)
from stridit.core.hardware import worker_gpu_env
from stridit.core.protocol import (
    Message,
    make_command,
    make_event,
    read_message,
    write_message,
)

logger = logging.getLogger(__name__)

GPU_ROLES = frozenset({"tracker", "matting", "gpu"})
DEFAULT_MAX_RESTARTS = 3

EventCallback = Callable[[str, Message], None]


def build_worker_command(role: str) -> list[str]:
    """Return the subprocess command list for ``role`` in dev or frozen mode (D-13)."""
    if bool(getattr(sys, "frozen", False)):
        return [sys.executable, "--worker-role", role]
    return [sys.executable, "-m", "stridit.workers", role]


def _windows_creationflags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


class GpuWorkerConflictError(VmtError):
    """Raised when attempting to start a second concurrent GPU worker (D-07)."""


class RestartLimitExceededError(InternalError):
    """Raised when a worker exceeds its configured restart budget."""


@dataclass
class _WorkerHandle:
    role: str
    proc: subprocess.Popen[bytes]
    write_lock: threading.Lock
    pending: dict[str, Future[Message]]
    stopping: threading.Event
    reader_thread: threading.Thread
    stderr_thread: threading.Thread


class WorkerSupervisor:
    """Context-managed supervisor for out-of-process application workers."""

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        max_restarts: int = DEFAULT_MAX_RESTARTS,
        on_event: EventCallback | None = None,
    ) -> None:
        self._gpu_index = gpu_index
        self._max_restarts = max_restarts
        self._on_event = on_event
        self._lock = threading.Lock()
        self._workers: dict[str, _WorkerHandle] = {}
        self._restart_counts: dict[str, int] = {}

    def is_running(self, role: str) -> bool:
        with self._lock:
            handle = self._workers.get(role)
            return handle is not None and handle.proc.poll() is None

    def get_pid(self, role: str) -> int | None:
        with self._lock:
            handle = self._workers.get(role)
            if handle is None or handle.proc.poll() is not None:
                return None
            return handle.proc.pid

    def active_gpu_role(self) -> str | None:
        with self._lock:
            for role in GPU_ROLES:
                handle = self._workers.get(role)
                if handle is not None and handle.proc.poll() is None:
                    return role
            return None

    def start_worker(
        self,
        role: str,
        *,
        handshake_timeout: float = 5.0,
        is_restart: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Spawn ``python -m stridit.workers <role>`` and complete the handshake."""
        with self._lock:
            existing = self._workers.get(role)
            if existing is not None and existing.proc.poll() is None:
                raise BadInputError(f"Worker {role!r} is already running")

            if role in GPU_ROLES:
                for other in GPU_ROLES:
                    other_h = self._workers.get(other)
                    if other_h is not None and other_h.proc.poll() is None:
                        raise GpuWorkerConflictError(
                            f"Cannot start GPU worker {role!r} while {other!r} is running (D-07)"
                        )

            if is_restart:
                count = self._restart_counts.get(role, 0) + 1
                if count > self._max_restarts:
                    raise RestartLimitExceededError(
                        f"Worker {role!r} exceeded restart limit ({self._max_restarts})"
                    )
                self._restart_counts[role] = count

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env.setdefault("HF_HUB_OFFLINE", "1")
            if role in GPU_ROLES:
                env.update(worker_gpu_env(self._gpu_index))

            proc = subprocess.Popen(
                build_worker_command(role),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                creationflags=_windows_creationflags(),
            )

            stopping = threading.Event()
            pending: dict[str, Future[Message]] = {}
            write_lock = threading.Lock()

            handle = _WorkerHandle(
                role=role,
                proc=proc,
                write_lock=write_lock,
                pending=pending,
                stopping=stopping,
                reader_thread=threading.Thread(
                    target=self._reader_loop,
                    args=(role, proc, pending, stopping),
                    name=f"vmt-ipc-{role}",
                    daemon=True,
                ),
                stderr_thread=threading.Thread(
                    target=self._stderr_loop,
                    args=(role, proc),
                    name=f"vmt-stderr-{role}",
                    daemon=True,
                ),
            )
            self._workers[role] = handle
            handle.reader_thread.start()
            handle.stderr_thread.start()

        # Complete handshake (cancellable when cancel_event is provided)
        fut = self.send_command(role, "sys.handshake", {})
        if cancel_event is None:
            reply = fut.result(timeout=handshake_timeout)
            return dict(reply.payload)
        deadline = time.monotonic() + handshake_timeout
        while True:
            if cancel_event.is_set():
                self.stop_worker(role, timeout=0.3)
                raise CancelledError(f"Cancelled starting worker {role!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self.stop_worker(role, timeout=0.3)
                raise FutureTimeoutError(f"Timed out waiting for {role!r} handshake")
            try:
                reply = fut.result(timeout=min(0.05, remaining))
                return dict(reply.payload)
            except FutureTimeoutError:
                continue

    def send_command(
        self,
        role: str,
        name: str,
        payload: dict[str, Any] | None = None,
    ) -> Future[Message]:
        """Send a command asynchronously and return a ``Future`` for its reply."""
        with self._lock:
            handle = self._workers.get(role)
            if handle is None or handle.proc.poll() is not None:
                raise InternalError(f"Worker {role!r} is not running")
            if handle.proc.stdin is None:
                raise InternalError(f"Worker {role!r} stdin is closed")

            cmd = make_command(name, payload)
            fut: Future[Message] = Future()
            handle.pending[cmd.id] = fut

        try:
            with handle.write_lock:
                write_message(handle.proc.stdin, cmd)
        except Exception as exc:
            with self._lock:
                handle.pending.pop(cmd.id, None)
            fut.set_exception(InternalError(f"Failed to send {name} to {role}: {exc}"))
        return fut

    def stop_worker(self, role: str, *, timeout: float = 2.0) -> None:
        """Gracefully shut down a worker and ensure its process exits."""
        with self._lock:
            handle = self._workers.pop(role, None)
        if handle is None:
            return

        handle.stopping.set()
        if handle.proc.poll() is None and handle.proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError), handle.write_lock:
                write_message(handle.proc.stdin, make_command("sys.shutdown", {}))
            with contextlib.suppress(OSError):
                handle.proc.stdin.close()

        try:
            handle.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            handle.proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                handle.proc.wait(timeout=2.0)

        handle.reader_thread.join(timeout=1.0)
        handle.stderr_thread.join(timeout=1.0)

        # Ensure no caller remains blocked on pending futures after stop_worker()
        stop_err = CancelledError(f"Worker {role!r} stopped")
        with self._lock:
            remaining = list(handle.pending.values())
            handle.pending.clear()
        for fut in remaining:
            if not fut.done():
                fut.set_exception(stop_err)

    def shutdown_all(self) -> None:
        """Stop all running workers cleanly so zero orphan processes remain."""
        with self._lock:
            roles = list(self._workers.keys())
        for role in roles:
            self.stop_worker(role)

    def _emit(self, role: str, msg: Message) -> None:
        if self._on_event is not None:
            try:
                self._on_event(role, msg)
            except Exception:
                logger.exception("Supervisor event callback failed for %s.%s", role, msg.name)

    def _reader_loop(
        self,
        role: str,
        proc: subprocess.Popen[bytes],
        pending: dict[str, Future[Message]],
        stopping: threading.Event,
    ) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            while True:
                msg = read_message(stdout)
                if msg is None:
                    break
                if msg.kind in ("res", "err") and msg.reply_to is not None:
                    with self._lock:
                        fut = pending.pop(msg.reply_to, None)
                    if fut is not None and not fut.done():
                        if msg.kind == "err":
                            code = str(msg.payload.get("code", "E_INTERNAL"))
                            detail = str(msg.payload.get("detail", ""))
                            ctx = msg.payload.get("context", {})
                            fut.set_exception(
                                error_from_code(
                                    code,
                                    detail,
                                    **(ctx if isinstance(ctx, dict) else {}),
                                )
                            )
                        else:
                            fut.set_result(msg)
                else:
                    self._emit(role, msg)
        except Exception as exc:
            if not stopping.is_set():
                logger.warning("IPC reader error for worker %s: %s", role, exc)
        finally:
            if stopping.is_set():
                stop_err = CancelledError(f"Worker {role!r} stopped")
                with self._lock:
                    remaining = list(pending.values())
                    pending.clear()
                for fut in remaining:
                    if not fut.done():
                        fut.set_exception(stop_err)
            else:
                # Unexpected exit -> fail pending futures and emit crash event (NFR-R1)
                rc = proc.poll()
                if rc is None:
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        rc = proc.wait(timeout=1.0)
                user_msg = format_user_message(MessageKey.WORKER_CRASHED, role=role)
                crash_err = InternalError(f"Worker {role!r} crashed (exit={rc})")
                with self._lock:
                    remaining = list(pending.values())
                    pending.clear()
                    if self._workers.get(role) and self._workers[role].proc is proc:
                        self._workers.pop(role, None)
                for fut in remaining:
                    if not fut.done():
                        fut.set_exception(crash_err)
                self._emit(
                    role,
                    make_event(
                        "worker.crashed",
                        {"role": role, "returncode": rc, "message": user_msg},
                    ),
                )

    def _stderr_loop(self, role: str, proc: subprocess.Popen[bytes]) -> None:
        stderr = proc.stderr
        if stderr is None:
            return
        for raw_line in stderr:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            if line:
                logger.debug("[worker:%s] %s", role, line)

    def __enter__(self) -> WorkerSupervisor:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.shutdown_all()
