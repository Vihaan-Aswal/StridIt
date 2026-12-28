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
import uuid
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


@dataclass(frozen=True, slots=True)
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
            or isinstance(w, bool)
            or not isinstance(w, int)
            or isinstance(h, bool)
            or not isinstance(h, int)
            or isinstance(stride, bool)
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
    """Context-managed sender channel enforcing the 4-block unacked cap with slot pooling."""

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
        self._channel_id = uuid.uuid4().hex[:6]
        self._max_unacked = max_unacked
        self._next_slot_id = 0
        self._reserved = 0
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        # Active in-flight leases: shm_name -> (slot_idx, SharedMemory)
        self._unacked: dict[str, tuple[int, shared_memory.SharedMemory]] = {}
        # Idle reusable pool slots: (slot_idx, SharedMemory)
        self._free_slots: list[tuple[int, shared_memory.SharedMemory]] = []
        # Retired oversized/replaced blocks awaiting cleanup on close()
        self._closed = False

    @property
    def unacked_count(self) -> int:
        with self._lock:
            return len(self._unacked)

    @staticmethod
    def _destroy_shm(shm: shared_memory.SharedMemory) -> None:
        with contextlib.suppress(OSError):
            shm.close()
        with contextlib.suppress(FileNotFoundError, OSError):
            shm.unlink()

    def _new_slot_name(self, slot_idx: int) -> str:
        return shm_block_name(self._session_id, f"{self._role}{self._channel_id}", slot_idx)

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
        """Copy ``data`` into a pooled SHM slot and return its descriptor.

        Releases ``self._cond`` during OS allocation and memcpy so ``ack()`` never stalls.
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

        reused: tuple[int, shared_memory.SharedMemory] | None = None
        new_slot_idx: int | None = None
        with self._cond:
            if len(self._unacked) + self._reserved >= self._max_unacked:
                if timeout_sec > 0.0:
                    self._cond.wait_for(
                        lambda: (
                            (len(self._unacked) + self._reserved) < self._max_unacked
                            or self._closed
                        ),
                        timeout=timeout_sec,
                    )
                if self._closed or (len(self._unacked) + self._reserved) >= self._max_unacked:
                    raise ShmBackpressureError(
                        f"SHM channel {self._role!r} reached cap of {self._max_unacked} "
                        "unacknowledged blocks"
                    )
            self._reserved += 1
            if self._free_slots:
                # Prefer the smallest free slot that already fits expected_bytes.
                fit_idx = -1
                for i, (_sidx, candidate) in enumerate(self._free_slots):
                    if candidate.size >= expected_bytes and (
                        fit_idx < 0 or candidate.size < self._free_slots[fit_idx][1].size
                    ):
                        fit_idx = i
                reused = self._free_slots.pop(fit_idx) if fit_idx >= 0 else self._free_slots.pop()
            if reused is None:
                self._next_slot_id += 1
                new_slot_idx = self._next_slot_id

        slot_idx: int
        shm: shared_memory.SharedMemory
        try:
            if reused is not None:
                slot_idx, shm = reused
                if shm.size < expected_bytes:
                    self._destroy_shm(shm)
                    with self._cond:
                        self._next_slot_id += 1
                        slot_idx = self._next_slot_id
                    name = self._new_slot_name(slot_idx)
                    shm = shared_memory.SharedMemory(name=name, create=True, size=expected_bytes)
            else:
                assert new_slot_idx is not None
                slot_idx = new_slot_idx
                name = self._new_slot_name(slot_idx)
                shm = shared_memory.SharedMemory(name=name, create=True, size=expected_bytes)

            buf = shm.buf
            if buf is None:
                raise RuntimeError(f"Failed to map SharedMemory {shm.name}")
            buf[:expected_bytes] = data
        except BaseException:
            if reused is not None and reused[1].buf is not None:
                pass
            with self._cond:
                self._reserved = max(0, self._reserved - 1)
                self._cond.notify_all()
            if "shm" in locals():
                self._destroy_shm(shm)
            raise

        with self._cond:
            self._reserved = max(0, self._reserved - 1)
            if self._closed:
                self._cond.notify_all()
                self._destroy_shm(shm)
                raise ShmBackpressureError(f"SHM channel {self._role!r} is closed")
            self._unacked[shm.name] = (slot_idx, shm)
            desc_name = shm.name

        return FrameDescriptor(shm=desc_name, w=w, h=h, fmt=fmt, stride=actual_stride)

    def ack(self, shm_name: str) -> bool:
        """Return ``shm_name``'s slot to the reusable pool after receiver acknowledgement."""
        with self._cond:
            entry = self._unacked.pop(shm_name, None)
            if entry is None:
                return False
            if self._closed:
                self._cond.notify_all()
                destroy_now = True
            else:
                self._free_slots.append(entry)
                self._cond.notify_all()
                destroy_now = False
        if destroy_now:
            self._destroy_shm(entry[1])
        return True

    def close(self) -> None:
        """Close and unlink all active and pooled shared-memory blocks."""
        with self._cond:
            self._closed = True
            all_blocks = [shm for _sidx, shm in self._unacked.values()]
            all_blocks.extend(shm for _sidx, shm in self._free_slots)
            self._unacked.clear()
            self._free_slots.clear()
            self._cond.notify_all()
        for shm in all_blocks:
            self._destroy_shm(shm)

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
