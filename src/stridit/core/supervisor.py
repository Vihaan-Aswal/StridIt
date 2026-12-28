"""Asynchronous worker supervisor with GPU mutual exclusion (M0-07, docs/03 §3, D-07).

Manages out-of-process worker lifecycles without blocking the caller/UI thread
(NFR-P6), translates unexpected worker exits into user-visible crash events
within <= 2 s (NFR-R1), enforces restart limits, pins GPU roles to the NVIDIA
GPU via ``hardware.worker_gpu_env()`` (FR-Y10), and guarantees at most one GPU
worker (``tracker`` or ``matting``) runs at any time (D-07).
"""

from __future__ import annotations

import contextlib
import ctypes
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


_JOB_OBJECT_EXTENDED_LIMIT_INFO = 9
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class _Win32JobObject:
    """Lightweight per-worker Win32 Job Object to terminate worker process trees.

    Assigns a worker subprocess with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` so
    any child processes (such as ``ffmpeg.exe``) are terminated on timeout or
    when the parent UI process exits unexpectedly. Silently falls back to a
    no-op on non-Windows platforms or if any Win32 call fails.
    """

    def __init__(self) -> None:
        self._handle: int = 0
        if os.name != "nt":
            return
        try:
            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k32.CreateJobObjectW.restype = ctypes.c_void_p
            k32.SetInformationJobObject.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_uint32,
            ]
            k32.SetInformationJobObject.restype = ctypes.c_int
            k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            k32.AssignProcessToJobObject.restype = ctypes.c_int
            k32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.TerminateJobObject.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int

            class _BasicLimitInfo(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _IoCounters(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _ExtendedLimitInfo(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BasicLimitInfo),
                    ("IoInfo", _IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            handle = k32.CreateJobObjectW(None, None)
            if not handle:
                return
            info = _ExtendedLimitInfo()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(
                handle,
                _JOB_OBJECT_EXTENDED_LIMIT_INFO,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                k32.CloseHandle(handle)
                return
            self._handle = int(handle)
        except Exception as exc:
            logger.debug("Win32 Job Object unavailable: %s", exc)
            self._handle = 0

    @property
    def active(self) -> bool:
        return self._handle != 0

    def assign(self, proc: subprocess.Popen[bytes]) -> bool:
        if not self._handle or os.name != "nt":
            return False
        raw_handle = getattr(proc, "_handle", None)
        if not isinstance(raw_handle, int) or raw_handle == 0:
            return False
        try:
            k32 = ctypes.windll.kernel32
            return bool(k32.AssignProcessToJobObject(ctypes.c_void_p(self._handle), raw_handle))
        except Exception as exc:
            logger.debug("AssignProcessToJobObject failed for pid=%s: %s", proc.pid, exc)
            return False

    def terminate(self, exit_code: int = 1) -> None:
        if not self._handle or os.name != "nt":
            return
        with contextlib.suppress(Exception):
            ctypes.windll.kernel32.TerminateJobObject(
                ctypes.c_void_p(self._handle), ctypes.c_uint32(exit_code)
            )

    def close(self) -> None:
        if not self._handle or os.name != "nt":
            return
        handle = self._handle
        self._handle = 0
        with contextlib.suppress(Exception):
            ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))


@dataclass
class _WorkerHandle:
    role: str
    proc: subprocess.Popen[bytes]
    write_lock: threading.Lock
    pending_lock: threading.Lock
    pending: dict[str, Future[Message]]
    stopping: threading.Event
    alive: bool
    reader_thread: threading.Thread
    stderr_thread: threading.Thread
    job: _Win32JobObject | None = None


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
        self._starting_roles: set[str] = set()
        self._restart_counts: dict[str, int] = {}

    def is_running(self, role: str) -> bool:
        with self._lock:
            handle = self._workers.get(role)
            return handle is not None and handle.alive and handle.proc.poll() is None

    def get_pid(self, role: str) -> int | None:
        with self._lock:
            handle = self._workers.get(role)
            if handle is None or not handle.alive or handle.proc.poll() is not None:
                return None
            return handle.proc.pid

    def active_gpu_role(self) -> str | None:
        with self._lock:
            for role in GPU_ROLES:
                handle = self._workers.get(role)
                if handle is not None and handle.alive and handle.proc.poll() is None:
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
            if role in self._starting_roles or (
                existing is not None and existing.alive and existing.proc.poll() is None
            ):
                raise BadInputError(f"Worker {role!r} is already running")

            if role in GPU_ROLES:
                for other in GPU_ROLES:
                    if other in self._starting_roles:
                        raise GpuWorkerConflictError(
                            f"Cannot start GPU worker {role!r} while {other!r} is starting (D-07)"
                        )
                    other_h = self._workers.get(other)
                    if other_h is not None and other_h.alive and other_h.proc.poll() is None:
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

            self._starting_roles.add(role)

        # Build env and spawn subprocess outside global _lock to avoid stalling other workers.
        proc: subprocess.Popen[bytes] | None = None
        job: _Win32JobObject | None = None
        try:
            env = os.environ.copy()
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
            job = _Win32JobObject()
            if not job.assign(proc):
                job.close()
                job = None

            stopping = threading.Event()
            pending: dict[str, Future[Message]] = {}
            pending_lock = threading.Lock()
            write_lock = threading.Lock()

            handle = _WorkerHandle(
                role=role,
                proc=proc,
                write_lock=write_lock,
                pending_lock=pending_lock,
                pending=pending,
                stopping=stopping,
                alive=True,
                reader_thread=threading.Thread(
                    target=self._reader_loop,
                    args=(role, proc, pending, pending_lock, stopping),
                    name=f"vmt-ipc-{role}",
                    daemon=True,
                ),
                stderr_thread=threading.Thread(
                    target=self._stderr_loop,
                    args=(role, proc),
                    name=f"vmt-stderr-{role}",
                    daemon=True,
                ),
                job=job,
            )
            with self._lock:
                self._workers[role] = handle
                self._starting_roles.discard(role)
            handle.reader_thread.start()
            handle.stderr_thread.start()
        except BaseException:
            with self._lock:
                self._starting_roles.discard(role)
            if job is not None:
                job.terminate()
                job.close()
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
            raise

        # Complete handshake (event-based wait when cancel_event is provided)
        fut = self.send_command(role, "sys.handshake", {})
        if cancel_event is None:
            reply = fut.result(timeout=handshake_timeout)
            return dict(reply.payload)
        done_ev = threading.Event()
        fut.add_done_callback(lambda _f: done_ev.set())
        deadline = time.monotonic() + handshake_timeout
        while not done_ev.is_set():
            if cancel_event.is_set():
                self.stop_worker(role, timeout=0.3)
                raise CancelledError(f"Cancelled starting worker {role!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self.stop_worker(role, timeout=0.3)
                raise FutureTimeoutError(f"Timed out waiting for {role!r} handshake")
            done_ev.wait(timeout=min(0.05, remaining))
        reply = fut.result(timeout=0.1)
        return dict(reply.payload)

    def send_command(
        self,
        role: str,
        name: str,
        payload: dict[str, Any] | None = None,
    ) -> Future[Message]:
        """Send a command asynchronously and return a ``Future`` for its reply."""
        with self._lock:
            handle = self._workers.get(role)
        if handle is None or not handle.alive:
            raise InternalError(f"Worker {role!r} is not running")
        stdin = handle.proc.stdin
        if stdin is None:
            raise InternalError(f"Worker {role!r} stdin is closed")

        cmd = make_command(name, payload)
        fut: Future[Message] = Future()
        with handle.pending_lock:
            if not handle.alive:
                raise InternalError(f"Worker {role!r} is not running")
            handle.pending[cmd.id] = fut

        try:
            with handle.write_lock:
                write_message(stdin, cmd)
        except Exception as exc:
            with handle.pending_lock:
                handle.pending.pop(cmd.id, None)
            fut.set_exception(InternalError(f"Failed to send {name} to {role}: {exc}"))
        return fut

    @staticmethod
    def _close_pipes(proc: subprocess.Popen[bytes]) -> None:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                with contextlib.suppress(OSError, ValueError):
                    pipe.close()

    def _begin_stop_handle(self, handle: _WorkerHandle) -> None:
        handle.stopping.set()
        handle.alive = False
        if handle.proc.poll() is None and handle.proc.stdin is not None:
            with contextlib.suppress(OSError, ValueError), handle.write_lock:
                write_message(handle.proc.stdin, make_command("sys.shutdown", {}))
            with contextlib.suppress(OSError, ValueError):
                handle.proc.stdin.close()

    def _finish_stop_handle(self, handle: _WorkerHandle, *, deadline: float) -> None:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            handle.proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            if handle.job is not None:
                handle.job.terminate()
            with contextlib.suppress(OSError):
                handle.proc.kill()
            self._close_pipes(handle.proc)
            with contextlib.suppress(subprocess.TimeoutExpired):
                handle.proc.wait(timeout=2.0)
        finally:
            if handle.job is not None:
                handle.job.close()
                handle.job = None

        handle.reader_thread.join(timeout=1.0)
        handle.stderr_thread.join(timeout=1.0)

        stop_err = CancelledError(f"Worker {handle.role!r} stopped")
        with handle.pending_lock:
            remaining_futs = list(handle.pending.values())
            handle.pending.clear()
        for fut in remaining_futs:
            if not fut.done():
                fut.set_exception(stop_err)

    def stop_worker(self, role: str, *, timeout: float = 2.0) -> None:
        """Gracefully shut down a worker and ensure its process exits."""
        with self._lock:
            handle = self._workers.pop(role, None)
        if handle is None:
            return
        self._begin_stop_handle(handle)
        self._finish_stop_handle(handle, deadline=time.monotonic() + timeout)

    def shutdown_all(self, *, timeout: float = 2.0) -> None:
        """Stop all running workers concurrently so zero orphan processes remain."""
        with self._lock:
            handles = list(self._workers.values())
            self._workers.clear()
        if not handles:
            return
        for handle in handles:
            self._begin_stop_handle(handle)
        deadline = time.monotonic() + timeout
        for handle in handles:
            self._finish_stop_handle(handle, deadline=deadline)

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
        pending_lock: threading.Lock,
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
                    with pending_lock:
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
                with pending_lock:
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
                    handle = self._workers.get(role)
                    if handle is not None and handle.proc is proc:
                        handle.alive = False
                        self._workers.pop(role, None)
                with pending_lock:
                    remaining = list(pending.values())
                    pending.clear()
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
