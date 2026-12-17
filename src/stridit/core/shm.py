"""Shared-memory frame and mask transport with acks and back-pressure (M0-06, docs/04 §1).

Lifecycle:
1. Sender creates a named ``SharedMemory`` block via ``identity.shm_block_name()``.
2. Receiver opens it by name, copies/reads the bytes, and closes its handle.
3. Receiver sends an ``ack`` carrying the block name.
4. Sender closes and unlinks the block upon receiving ``ack``.

Hard cap: at most ``MAX_UNACKED_BLOCKS`` (4) unacknowledged blocks per channel.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Any, Literal

from stridit.core.errors import BadInputError
from stridit.core.identity import shm_block_name

MAX_UNACKED_BLOCKS = 4
MAX_SHM_CHUNK_BYTES = 512 * 1024 * 1024  # 512 MiB cap for contiguous SHM chunk buffers


def plan_shm_frame_count(
    crop_w: int,
    crop_h: int,
    desired_frames: int,
    max_bytes: int = MAX_SHM_CHUNK_BYTES,
    *,
    include_prefetch: bool = False,
) -> int:
    """Largest frame count whose SHM chunk buffers fit within ``max_bytes``.

    Per-frame layout (matte chunk buffers): input ``rgb24`` at ``crop_w * crop_h * 3``
    bytes plus output ``gray8`` alpha at ``crop_w * crop_h`` bytes (plus an extra
    ``rgb24`` prefetch buffer when ``include_prefetch=True``); the seed mask
    buffer (``crop_w * crop_h`` bytes, once per chunk) is accounted separately.
    Returns ``max(1, min(desired, (max_bytes - seed) // per_frame))`` so the
    in+out+seed(+prefetch) total never exceeds the cap for any returned count > 1;
    a single frame is always returned (buffer creation then enforces the cap honestly).
    """
    if crop_w < 1 or crop_h < 1:
        raise BadInputError(f"Crop dimensions must be >= 1, got {crop_w}x{crop_h}")
    if desired_frames < 1:
        raise BadInputError(f"desired_frames must be >= 1, got {desired_frames}")
    if max_bytes < 1:
        raise BadInputError(f"max_bytes must be >= 1, got {max_bytes}")
    bytes_per_px = (3 + 1 + 3) if include_prefetch else (3 + 1)
    per_frame = crop_w * crop_h * bytes_per_px
    seed_bytes = crop_w * crop_h
    available = max_bytes - seed_bytes
    if available < per_frame:
        return 1
    return max(1, min(desired_frames, available // per_frame))


PixelFormat = Literal["rgb24", "gray8", "gray16", "rgba32", "grayf32", "gbrapf32"]
BYTES_PER_PIXEL: dict[str, int] = {
    "gray8": 1,
    "gray16": 2,
    "rgb24": 3,
    "rgba32": 4,
    "grayf32": 4,
    "gbrapf32": 16,
}


class ShmBackpressureError(RuntimeError):
    """Raised when a channel exceeds MAX_UNACKED_BLOCKS without acks."""


@dataclass(frozen=True)
class FrameDescriptor:
    """Frame/mask shared-memory descriptor matching docs/04 §1."""

    shm: str
    w: int
    h: int
    fmt: PixelFormat
    stride: int

    @property
    def nbytes(self) -> int:
        return self.stride * self.h

    def to_dict(self) -> dict[str, Any]:
        return {
            "shm": self.shm,
            "w": self.w,
            "h": self.h,
            "fmt": self.fmt,
            "stride": self.stride,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FrameDescriptor:
        fmt = raw.get("fmt")
        if not isinstance(fmt, str) or fmt not in BYTES_PER_PIXEL:
            raise BadInputError(f"Unsupported pixel format: {fmt!r}")
        shm = raw.get("shm")
        w = raw.get("w")
        h = raw.get("h")
        stride = raw.get("stride")
        if (
            not isinstance(shm, str)
            or not shm
            or not isinstance(w, int)
            or not isinstance(h, int)
            or not isinstance(stride, int)
            or w <= 0
            or h <= 0
            or stride < w * BYTES_PER_PIXEL[fmt]
        ):
            raise BadInputError(f"Invalid FrameDescriptor: {raw!r}")
        return cls(
            shm=shm,
            w=w,
            h=h,
            fmt=fmt,  # type: ignore[arg-type]
            stride=stride,
        )


@contextlib.contextmanager
def open_shm_frame(desc: FrameDescriptor) -> Any:
    """Zero-copy context manager yielding a ``memoryview`` of ``desc.nbytes``."""
    shm = shared_memory.SharedMemory(name=desc.shm, create=False)
    view: memoryview | None = None
    try:
        buf = shm.buf
        if buf is None:
            raise BadInputError(f"SharedMemory buffer unavailable for {desc.shm}")
        view = buf[: desc.nbytes]
        yield view
    finally:
        if view is not None:
            view.release()
        shm.close()


def read_shm_frame(desc: FrameDescriptor) -> bytes:
    """Receiver-side helper: attach to ``desc.shm``, copy ``nbytes``, and close handle."""
    with open_shm_frame(desc) as view:
        return bytes(view)


class ShmSenderChannel:
    """Context-managed sender channel enforcing the 4-block unacked cap."""

    def __init__(
        self,
        session_id: str,
        role: str,
        *,
        max_unacked: int = MAX_UNACKED_BLOCKS,
    ) -> None:
        if max_unacked < 1 or max_unacked > MAX_UNACKED_BLOCKS:
            raise ValueError(f"max_unacked must be in 1..{MAX_UNACKED_BLOCKS}, got {max_unacked}")
        self._session_id = session_id
        self._role = role
        self._max_unacked = max_unacked
        self._seq = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._unacked: dict[str, shared_memory.SharedMemory] = {}

    @property
    def unacked_count(self) -> int:
        with self._lock:
            return len(self._unacked)

    def send_frame(
        self,
        data: bytes | bytearray | memoryview,
        *,
        w: int,
        h: int,
        fmt: PixelFormat,
        stride: int | None = None,
        timeout_sec: float = 0.0,
    ) -> FrameDescriptor:
        """Allocate a named SHM block, copy ``data``, and return its descriptor.

        If ``max_unacked`` blocks are already in flight, waits up to ``timeout_sec``
        before raising ``ShmBackpressureError``.
        """
        bpp = BYTES_PER_PIXEL[fmt]
        actual_stride = stride if stride is not None else w * bpp
        expected_bytes = actual_stride * h
        if len(data) != expected_bytes:
            raise BadInputError(
                f"Frame byte length mismatch: expected {expected_bytes}, got {len(data)}"
            )

        with self._cond:
            if len(self._unacked) >= self._max_unacked:
                if timeout_sec > 0.0:
                    self._cond.wait_for(
                        lambda: len(self._unacked) < self._max_unacked,
                        timeout=timeout_sec,
                    )
                if len(self._unacked) >= self._max_unacked:
                    raise ShmBackpressureError(
                        f"SHM channel {self._role!r} reached cap of {self._max_unacked} "
                        "unacknowledged blocks"
                    )

            self._seq += 1
            name = shm_block_name(self._session_id, self._role, self._seq)
            shm = shared_memory.SharedMemory(name=name, create=True, size=expected_bytes)
            try:
                buf = shm.buf
                if buf is None:
                    raise RuntimeError(f"Failed to map SharedMemory {name}")
                buf[:expected_bytes] = data
            except BaseException:
                with contextlib.suppress(OSError):
                    shm.close()
                with contextlib.suppress(FileNotFoundError, OSError):
                    shm.unlink()
                raise
            self._unacked[name] = shm

        return FrameDescriptor(shm=name, w=w, h=h, fmt=fmt, stride=actual_stride)

    def ack(self, shm_name: str) -> bool:
        """Close and unlink ``shm_name`` after receiver acknowledgement."""
        with self._cond:
            shm = self._unacked.pop(shm_name, None)
            if shm is None:
                return False
            self._cond.notify_all()

        with contextlib.suppress(OSError):
            shm.close()
        with contextlib.suppress(FileNotFoundError, OSError):
            shm.unlink()
        return True

    def close(self) -> None:
        """Close and unlink all remaining unacknowledged blocks."""
        with self._cond:
            remaining = list(self._unacked.values())
            self._unacked.clear()
            self._cond.notify_all()
        for shm in remaining:
            with contextlib.suppress(OSError):
                shm.close()
            with contextlib.suppress(FileNotFoundError, OSError):
                shm.unlink()

    def __enter__(self) -> ShmSenderChannel:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class ShmChunkBuffer:
    """Context-managed contiguous SharedMemory block for zero-disk chunk streaming (v0.2-B).

    Owner (``create=True``) allocates and unlinks on close; attachers (``create=False``)
    only close their handle so the block remains live for the owner's lifetime.
    """

    def __init__(
        self,
        name: str,
        size_bytes: int = 0,
        *,
        create: bool = True,
    ) -> None:
        if create and size_bytes <= 0:
            raise BadInputError(f"ShmChunkBuffer size_bytes must be > 0, got {size_bytes}")
        if create and size_bytes > MAX_SHM_CHUNK_BYTES:
            raise BadInputError(
                f"ShmChunkBuffer size {size_bytes} exceeds cap ({MAX_SHM_CHUNK_BYTES})"
            )
        self._create = create
        self._closed = False
        self._shm = shared_memory.SharedMemory(
            name=name,
            create=create,
            size=size_bytes if create else 0,
        )
        self.name = self._shm.name
        self.nbytes = size_bytes if create else int(self._shm.size)

    @property
    def buf(self) -> memoryview:
        if self._closed or self._shm.buf is None:
            raise BadInputError(f"ShmChunkBuffer {self.name!r} is closed")
        return self._shm.buf

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(OSError):
            self._shm.close()
        if self._create:
            with contextlib.suppress(FileNotFoundError, OSError):
                self._shm.unlink()

    def __enter__(self) -> ShmChunkBuffer:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
