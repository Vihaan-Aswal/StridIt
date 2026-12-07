"""Ephemeral session mask store with chunked packbits+zlib compression (M3-06, docs/04 §4).

Stores proxy-resolution binary masks in ``<session_dir>/masks/chunk_<k>.vmk``
using atomic writes, SHA-256 integrity checks, ``ai`` vs ``locked`` key flags
(FR-C04), and content-keyed cache invalidation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import zlib
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from vmt.core.atomic import atomic_write_bytes, atomic_write_json
from vmt.core.errors import BadInputError

logger = logging.getLogger(__name__)

VMK_MAGIC = b"VMK1"
CODEC_PACKBITS_ZLIB = 1
DEFAULT_CHUNK_SIZE = 32
INDEX_FILENAME = "index.json"

KeyFlag = Literal["ai", "locked"]
_FLAG_NONE = 0
_FLAG_AI = 1
_FLAG_LOCKED = 2


def _encode_chunk(
    start_frame: int,
    count: int,
    w: int,
    h: int,
    frames: dict[int, tuple[KeyFlag, bytes]],
) -> bytes:
    """Serialize a chunk into ``VMK1`` binary format."""
    parts: list[bytes] = [
        struct.pack("<4sIIIIB", VMK_MAGIC, start_frame, count, w, h, CODEC_PACKBITS_ZLIB)
    ]
    flags = bytearray(count)
    lengths = bytearray()
    payloads: list[bytes] = []
    for offset in range(count):
        entry = frames.get(start_frame + offset)
        if entry is None:
            flags[offset] = _FLAG_NONE
            lengths.extend(struct.pack("<I", 0))
        else:
            kflag, blob = entry
            flags[offset] = _FLAG_LOCKED if kflag == "locked" else _FLAG_AI
            lengths.extend(struct.pack("<I", len(blob)))
            payloads.append(blob)
    parts.append(bytes(flags))
    parts.append(bytes(lengths))
    parts.extend(payloads)
    return b"".join(parts)


def _decode_chunk(raw: bytes) -> tuple[int, int, int, int, dict[int, tuple[KeyFlag, bytes]]]:
    header_size = struct.calcsize("<4sIIIIB")
    if len(raw) < header_size:
        raise ValueError("VMK chunk truncated in header")
    magic, start_frame, count, w, h, codec_id = struct.unpack("<4sIIIIB", raw[:header_size])
    if magic != VMK_MAGIC or codec_id != CODEC_PACKBITS_ZLIB:
        raise ValueError(f"Unsupported VMK header: magic={magic!r}, codec={codec_id}")

    pos = header_size
    if len(raw) < pos + count + (4 * count):
        raise ValueError("VMK chunk truncated in table")
    flags = raw[pos : pos + count]
    pos += count
    lengths = struct.unpack(f"<{count}I", raw[pos : pos + (4 * count)])
    pos += 4 * count

    frames: dict[int, tuple[KeyFlag, bytes]] = {}
    for offset in range(count):
        blen = lengths[offset]
        if len(raw) < pos + blen:
            raise ValueError("VMK chunk truncated in payload")
        blob = raw[pos : pos + blen]
        pos += blen
        fval = flags[offset]
        if fval != _FLAG_NONE and blen > 0:
            kflag: KeyFlag = "locked" if fval == _FLAG_LOCKED else "ai"
            frames[start_frame + offset] = (kflag, blob)
    return start_frame, count, w, h, frames


class MaskStore:
    """Chunked, integrity-checked, ephemeral session mask store (docs/04 §4)."""

    def __init__(
        self,
        session_dir: Path,
        *,
        width: int,
        height: int,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        cache_key: str = "",
    ) -> None:
        if width <= 0 or height <= 0 or chunk_size <= 0:
            raise BadInputError("MaskStore width, height, and chunk_size must be positive")
        self.masks_dir = session_dir / "masks"
        self.masks_dir.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.chunk_size = chunk_size
        self._index_path = self.masks_dir / INDEX_FILENAME
        self._cache_key = cache_key
        self._chunk_hashes: dict[str, str] = {}
        self._states: dict[int, KeyFlag] = {}
        self._load_index()

    def _load_index(self) -> None:
        if not self._index_path.is_file():
            self._save_index()
            return
        try:
            data = json.loads(self._index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._save_index()
            return
        if isinstance(data, dict):
            if not self._cache_key and isinstance(data.get("cache_key"), str):
                self._cache_key = data["cache_key"]
            raw_hashes = data.get("chunks")
            if isinstance(raw_hashes, dict):
                self._chunk_hashes = {str(k): str(v) for k, v in raw_hashes.items()}
            raw_states = data.get("states")
            if isinstance(raw_states, dict):
                for k, v in raw_states.items():
                    if v in ("ai", "locked"):
                        self._states[int(k)] = v

    def _save_index(self) -> None:
        payload: dict[str, Any] = {
            "width": self.width,
            "height": self.height,
            "chunk_size": self.chunk_size,
            "cache_key": self._cache_key,
            "chunks": self._chunk_hashes,
            "states": {str(k): v for k, v in sorted(self._states.items())},
        }
        atomic_write_json(self._index_path, payload)

    def _chunk_id(self, frame_idx: int) -> int:
        return frame_idx // self.chunk_size

    def _chunk_path(self, chunk_id: int) -> Path:
        return self.masks_dir / f"chunk_{chunk_id:04d}.vmk"

    def _read_chunk_map(self, chunk_id: int) -> dict[int, tuple[KeyFlag, bytes]]:
        path = self._chunk_path(chunk_id)
        if not path.is_file():
            return {}
        raw = path.read_bytes()
        expected_sha = self._chunk_hashes.get(path.name)
        actual_sha = hashlib.sha256(raw).hexdigest().upper()
        if expected_sha is not None and actual_sha != expected_sha:
            logger.warning("Corrupt mask chunk %s (SHA-256 mismatch); discarding", path.name)
            path.unlink(missing_ok=True)
            self._chunk_hashes.pop(path.name, None)
            start = chunk_id * self.chunk_size
            for f in range(start, start + self.chunk_size):
                self._states.pop(f, None)
            self._save_index()
            return {}
        try:
            _start, _cnt, w, h, frames = _decode_chunk(raw)
        except ValueError as exc:
            logger.warning("Invalid mask chunk %s (%s); discarding", path.name, exc)
            path.unlink(missing_ok=True)
            self._chunk_hashes.pop(path.name, None)
            self._save_index()
            return {}
        if (w, h) != (self.width, self.height):
            return {}
        return frames

    def _write_chunk_map(self, chunk_id: int, frames: dict[int, tuple[KeyFlag, bytes]]) -> None:
        start = chunk_id * self.chunk_size
        raw = _encode_chunk(start, self.chunk_size, self.width, self.height, frames)
        path = self._chunk_path(chunk_id)
        atomic_write_bytes(path, raw)
        self._chunk_hashes[path.name] = hashlib.sha256(raw).hexdigest().upper()
        self._save_index()

    def put_mask(
        self,
        frame_idx: int,
        mask_u8: NDArray[np.uint8],
        *,
        key_flag: KeyFlag = "ai",
        force: bool = False,
    ) -> bool:
        """Store binary mask ``(H, W)`` for ``frame_idx``.

        Returns ``False`` without modifying the frame if it is ``locked`` and
        ``key_flag == 'ai'`` with ``force=False`` (FR-C04).
        """
        if frame_idx < 0:
            raise BadInputError(f"frame_idx must be >= 0, got {frame_idx}")
        if mask_u8.shape != (self.height, self.width):
            raise BadInputError(
                f"Mask shape mismatch: expected {(self.height, self.width)}, got {mask_u8.shape}"
            )
        if not force and key_flag == "ai" and self._states.get(frame_idx) == "locked":
            return False

        packed = np.packbits((mask_u8 > 127).astype(np.uint8).ravel()).tobytes()
        compressed = zlib.compress(packed, level=6)

        cid = self._chunk_id(frame_idx)
        frames = self._read_chunk_map(cid)
        frames[frame_idx] = (key_flag, compressed)
        self._states[frame_idx] = key_flag
        self._write_chunk_map(cid, frames)
        return True

    def get_mask(self, frame_idx: int) -> NDArray[np.uint8] | None:
        """Load binary mask ``(H, W)`` uint8 ``(0/255)`` for ``frame_idx``, or ``None``."""
        if frame_idx < 0:
            return None
        cid = self._chunk_id(frame_idx)
        frames = self._read_chunk_map(cid)
        entry = frames.get(frame_idx)
        if entry is None:
            return None
        _kflag, compressed = entry
        packed = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8)
        n_px = self.width * self.height
        bits = np.unpackbits(packed)[:n_px]
        return (bits.reshape((self.height, self.width)) * np.uint8(255)).astype(np.uint8)

    def get_key_flag(self, frame_idx: int) -> KeyFlag | None:
        return self._states.get(frame_idx)

    def list_states(self) -> dict[int, KeyFlag]:
        return dict(self._states)

    def clear(self) -> None:
        for p in self.masks_dir.glob("chunk_*.vmk"):
            p.unlink(missing_ok=True)
        self._chunk_hashes.clear()
        self._states.clear()
        self._save_index()

    def invalidate_if_key_changed(self, new_cache_key: str) -> bool:
        """Clear stored chunks if ``new_cache_key`` differs from the current key."""
        if new_cache_key == self._cache_key:
            return False
        self._cache_key = new_cache_key
        self.clear()
        return True

    def disk_usage_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.masks_dir.iterdir() if p.is_file())
