"""Ephemeral session mask store with chunked packbits+zlib compression (M3-06, docs/04 §4).

Stores proxy-resolution binary masks in ``<session_dir>/masks/chunk_<k>.vmk``
using atomic writes, SHA-256 integrity checks, ``ai`` vs ``locked`` key flags
(FR-C04), and content-keyed cache invalidation.

Multi-subject v2 (Stage 3A): every frame-keyed datum (binary mask, soft alpha,
crop alpha, key flag) is namespaced by ``obj_id >= 1``. ``obj_id=1`` keeps the
legacy unprefixed chunk filenames and legacy index entries read transparently
as obj 1; ``obj_id>=2`` uses ``chunk_obj<obj_id>_<k>.vmk`` (and alpha/crop
equivalents). Every public method takes optional ``obj_id: int = 1`` (the
container-wide ``clear``/``clear_alpha``/``disk_usage_bytes`` use ``None`` =
all objects to preserve their legacy whole-store semantics).
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import threading
import zlib
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from vmt.core.atomic import atomic_write_bytes, atomic_write_json
from vmt.core.errors import BadInputError

logger = logging.getLogger(__name__)

VMK_MAGIC = b"VMK1"
CODEC_PACKBITS_ZLIB = 1
CODEC_ALPHA_PNG = 2
CODEC_CROP_ALPHA_PNG = 3
_CROP_ALPHA_HDR = struct.Struct("<IIIIIIII")
DEFAULT_CHUNK_SIZE = 32
DEFAULT_CHUNK_CACHE_SIZE = 8
INDEX_FILENAME = "index.json"
INDEX_VERSION = 2


def _validate_obj_id(obj_id: int) -> int:
    if not isinstance(obj_id, int) or isinstance(obj_id, bool) or obj_id < 1:
        raise BadInputError(f"obj_id must be >= 1, got {obj_id!r}")
    return obj_id


@dataclass(frozen=True)
class CropAlphaEntry:
    """Native crop-resolution soft alpha + full-res bounding box for lossless export (v0.2-B)."""

    alpha_u8: NDArray[np.uint8]
    crop_box: tuple[int, int, int, int]
    full_w: int
    full_h: int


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
    *,
    codec_id: int = CODEC_PACKBITS_ZLIB,
) -> bytes:
    """Serialize a chunk into ``VMK1`` binary format."""
    parts: list[bytes] = [struct.pack("<4sIIIIB", VMK_MAGIC, start_frame, count, w, h, codec_id)]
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


def _decode_chunk(
    raw: bytes,
    *,
    expected_codec: int = CODEC_PACKBITS_ZLIB,
) -> tuple[int, int, int, int, dict[int, tuple[KeyFlag, bytes]]]:
    header_size = struct.calcsize("<4sIIIIB")
    if len(raw) < header_size:
        raise ValueError("VMK chunk truncated in header")
    magic, start_frame, count, w, h, codec_id = struct.unpack("<4sIIIIB", raw[:header_size])
    if magic != VMK_MAGIC or codec_id != expected_codec:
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
        self._states: dict[tuple[int, int], KeyFlag] = {}
        self._alpha_frames: set[tuple[int, int]] = set()
        self._crop_alpha_frames: set[tuple[int, int]] = set()
        self._chunk_cache: OrderedDict[
            tuple[str, int, int], tuple[int, int, dict[int, tuple[KeyFlag, bytes]]]
        ] = OrderedDict()
        self._lock = threading.RLock()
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
                    if v not in ("ai", "locked"):
                        continue
                    # v2 keys are "<obj_id>:<frame>"; legacy v1 bare "<frame>" is obj 1.
                    try:
                        if ":" in str(k):
                            obj_s, frame_s = str(k).split(":", 1)
                            key = (int(obj_s), int(frame_s))
                        else:
                            key = (1, int(k))
                    except ValueError:
                        continue
                    if key[0] >= 1 and key[1] >= 0:
                        self._states[key] = v
            self._alpha_frames = self._parse_frame_refs(data.get("alpha_frames"))
            self._crop_alpha_frames = self._parse_frame_refs(data.get("crop_alpha_frames"))

    @staticmethod
    def _parse_frame_refs(raw: Any) -> set[tuple[int, int]]:
        """Parse alpha frame refs: legacy ``[frame]`` (obj 1) or v2 ``[[obj, frame]]``."""
        refs: set[tuple[int, int]] = set()
        if not isinstance(raw, list):
            return refs
        for item in raw:
            if isinstance(item, int) and not isinstance(item, bool):
                if item >= 0:
                    refs.add((1, item))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                raw_obj, raw_frame = item[0], item[1]
                if isinstance(raw_obj, bool) or isinstance(raw_frame, bool):
                    continue
                try:
                    obj_id, frame_idx = int(raw_obj), int(raw_frame)
                except (TypeError, ValueError):
                    continue
                if obj_id >= 1 and frame_idx >= 0:
                    refs.add((obj_id, frame_idx))
        return refs

    @staticmethod
    def _obj_id_from_chunk_name(name: str) -> int | None:
        """Obj owning a chunk filename; legacy unprefixed names belong to obj 1."""
        if "_obj" in name:
            tail = name.split("_obj", 1)[1]
            digits = ""
            for ch in tail:
                if not ch.isdigit():
                    break
                digits += ch
            try:
                obj_id = int(digits)
            except ValueError:
                return None
            return obj_id if obj_id >= 1 else None
        if name.startswith(("chunk_", "alpha_chunk_", "crop_alpha_chunk_")) and name.endswith(
            ".vmk"
        ):
            return 1
        return None

    def _obj_ids_locked(self) -> list[int]:
        """Sorted obj_ids with any stored data (caller must hold ``_lock``)."""
        ids = {obj for obj, _ in self._states}
        ids.update(obj for obj, _ in self._alpha_frames)
        ids.update(obj for obj, _ in self._crop_alpha_frames)
        for name in self._chunk_hashes:
            obj_id = self._obj_id_from_chunk_name(name)
            if obj_id is not None:
                ids.add(obj_id)
        return sorted(ids)

    def _save_index(self) -> None:
        with self._lock:
            payload: dict[str, Any] = {
                "version": INDEX_VERSION,
                "width": self.width,
                "height": self.height,
                "chunk_size": self.chunk_size,
                "cache_key": self._cache_key,
                "obj_ids": self._obj_ids_locked(),
                "chunks": self._chunk_hashes,
                "states": {f"{obj}:{frame}": v for (obj, frame), v in sorted(self._states.items())},
                "alpha_frames": [list(ref) for ref in sorted(self._alpha_frames)],
                "crop_alpha_frames": [list(ref) for ref in sorted(self._crop_alpha_frames)],
            }
            atomic_write_json(self._index_path, payload)

    def _chunk_id(self, frame_idx: int) -> int:
        return frame_idx // self.chunk_size

    @staticmethod
    def _obj_segment(obj_id: int) -> str:
        # obj 1 keeps legacy unprefixed names so v1 files read/write transparently.
        return "" if obj_id == 1 else f"_obj{obj_id}"

    def _chunk_path(self, chunk_id: int, obj_id: int = 1) -> Path:
        return self.masks_dir / f"chunk{self._obj_segment(obj_id)}_{chunk_id:04d}.vmk"

    def _alpha_chunk_path(self, chunk_id: int, obj_id: int = 1) -> Path:
        return self.masks_dir / f"alpha_chunk{self._obj_segment(obj_id)}_{chunk_id:04d}.vmk"

    def _crop_alpha_chunk_path(self, chunk_id: int, obj_id: int = 1) -> Path:
        return self.masks_dir / f"crop_alpha_chunk{self._obj_segment(obj_id)}_{chunk_id:04d}.vmk"

    @staticmethod
    def _cache_key_for(
        chunk_id: int,
        *,
        alpha: bool = False,
        crop_alpha: bool = False,
        obj_id: int = 1,
    ) -> tuple[str, int, int]:
        kind = "crop" if crop_alpha else ("alpha" if alpha else "mask")
        return (kind, obj_id, chunk_id)

    def _evict_chunk_cache(
        self,
        *,
        kind: str | None = None,
        obj_id: int | None = None,
        chunk_id: int | None = None,
    ) -> None:
        """Evict matching entries from ``_chunk_cache`` (caller must hold ``_lock``)."""
        if kind is not None and obj_id is not None and chunk_id is not None:
            self._chunk_cache.pop((kind, obj_id, chunk_id), None)
            return
        to_remove = [
            k
            for k in self._chunk_cache
            if (kind is None or k[0] == kind)
            and (obj_id is None or k[1] == obj_id)
            and (chunk_id is None or k[2] == chunk_id)
        ]
        for k in to_remove:
            self._chunk_cache.pop(k, None)

    def _store_chunk_cache(
        self,
        ckey: tuple[str, int, int],
        mtime_ns: int,
        size: int,
        frames: dict[int, tuple[KeyFlag, bytes]],
    ) -> None:
        self._chunk_cache[ckey] = (mtime_ns, size, dict(frames))
        self._chunk_cache.move_to_end(ckey)
        while len(self._chunk_cache) > DEFAULT_CHUNK_CACHE_SIZE:
            self._chunk_cache.popitem(last=False)

    def _read_chunk_map(
        self,
        chunk_id: int,
        *,
        alpha: bool = False,
        crop_alpha: bool = False,
        obj_id: int = 1,
    ) -> dict[int, tuple[KeyFlag, bytes]]:
        if crop_alpha:
            path = self._crop_alpha_chunk_path(chunk_id, obj_id)
            expected_codec = CODEC_CROP_ALPHA_PNG
        elif alpha:
            path = self._alpha_chunk_path(chunk_id, obj_id)
            expected_codec = CODEC_ALPHA_PNG
        else:
            path = self._chunk_path(chunk_id, obj_id)
            expected_codec = CODEC_PACKBITS_ZLIB
        ckey = self._cache_key_for(chunk_id, alpha=alpha, crop_alpha=crop_alpha, obj_id=obj_id)
        try:
            st = path.stat()
        except OSError:
            self._chunk_cache.pop(ckey, None)
            return {}
        cached = self._chunk_cache.get(ckey)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            self._chunk_cache.move_to_end(ckey)
            return dict(cached[2])
        raw = path.read_bytes()
        expected_sha = self._chunk_hashes.get(path.name)
        actual_sha = hashlib.sha256(raw).hexdigest().upper()
        if expected_sha is not None and actual_sha != expected_sha:
            logger.warning("Corrupt mask chunk %s (SHA-256 mismatch); discarding", path.name)
            self._chunk_cache.pop(ckey, None)
            path.unlink(missing_ok=True)
            self._chunk_hashes.pop(path.name, None)
            start = chunk_id * self.chunk_size
            for f in range(start, start + self.chunk_size):
                if crop_alpha:
                    self._crop_alpha_frames.discard((obj_id, f))
                elif alpha:
                    self._alpha_frames.discard((obj_id, f))
                else:
                    self._states.pop((obj_id, f), None)
            self._save_index()
            return {}
        try:
            _start, _cnt, w, h, frames = _decode_chunk(raw, expected_codec=expected_codec)
        except ValueError as exc:
            logger.warning("Invalid mask chunk %s (%s); discarding", path.name, exc)
            self._chunk_cache.pop(ckey, None)
            path.unlink(missing_ok=True)
            self._chunk_hashes.pop(path.name, None)
            start = chunk_id * self.chunk_size
            for f in range(start, start + self.chunk_size):
                if crop_alpha:
                    self._crop_alpha_frames.discard((obj_id, f))
                elif alpha:
                    self._alpha_frames.discard((obj_id, f))
                else:
                    self._states.pop((obj_id, f), None)
            self._save_index()
            return {}
        if not crop_alpha and (w, h) != (self.width, self.height):
            self._chunk_cache.pop(ckey, None)
            return {}
        self._store_chunk_cache(ckey, st.st_mtime_ns, st.st_size, frames)
        return dict(frames)

    def _write_chunk_map(
        self,
        chunk_id: int,
        frames: dict[int, tuple[KeyFlag, bytes]],
        *,
        alpha: bool = False,
        crop_alpha: bool = False,
        save_index: bool = True,
        obj_id: int = 1,
    ) -> None:
        start = chunk_id * self.chunk_size
        if crop_alpha:
            codec_id = CODEC_CROP_ALPHA_PNG
            path = self._crop_alpha_chunk_path(chunk_id, obj_id)
        elif alpha:
            codec_id = CODEC_ALPHA_PNG
            path = self._alpha_chunk_path(chunk_id, obj_id)
        else:
            codec_id = CODEC_PACKBITS_ZLIB
            path = self._chunk_path(chunk_id, obj_id)
        raw = _encode_chunk(
            start, self.chunk_size, self.width, self.height, frames, codec_id=codec_id
        )
        atomic_write_bytes(path, raw)
        self._chunk_hashes[path.name] = hashlib.sha256(raw).hexdigest().upper()
        ckey = self._cache_key_for(chunk_id, alpha=alpha, crop_alpha=crop_alpha, obj_id=obj_id)
        try:
            st = path.stat()
        except OSError:
            self._chunk_cache.pop(ckey, None)
        else:
            self._store_chunk_cache(ckey, st.st_mtime_ns, st.st_size, frames)
        if save_index:
            self._save_index()

    def put_mask(
        self,
        frame_idx: int,
        mask_u8: NDArray[np.uint8],
        *,
        key_flag: KeyFlag = "ai",
        force: bool = False,
        obj_id: int = 1,
    ) -> bool:
        """Store binary mask ``(H, W)`` for ``frame_idx``.

        Returns ``False`` without modifying the frame if it is ``locked`` and
        ``key_flag == 'ai'`` with ``force=False`` (FR-C04).
        """
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            raise BadInputError(f"frame_idx must be >= 0, got {frame_idx}")
        if mask_u8.shape != (self.height, self.width):
            raise BadInputError(
                f"Mask shape mismatch: expected {(self.height, self.width)}, got {mask_u8.shape}"
            )
        # packbits+zlib encode strictly outside the lock (6f4e058 invariant);
        # the locked guard is re-checked under the lock before writing.
        packed = np.packbits((mask_u8 > 127).astype(np.uint8).ravel()).tobytes()
        compressed = zlib.compress(packed, level=6)
        with self._lock:
            if not force and key_flag == "ai" and self._states.get((obj_id, frame_idx)) == "locked":
                return False

            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, obj_id=obj_id)
            frames[frame_idx] = (key_flag, compressed)
            self._states[(obj_id, frame_idx)] = key_flag
            self._write_chunk_map(cid, frames, obj_id=obj_id)
            return True

    def get_mask(self, frame_idx: int, *, obj_id: int = 1) -> NDArray[np.uint8] | None:
        """Load binary mask ``(H, W)`` uint8 ``(0/255)`` for ``frame_idx``, or ``None``."""
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            return None
        with self._lock:
            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, obj_id=obj_id)
            entry = frames.get(frame_idx)
            if entry is None:
                return None
            _kflag, compressed = entry
        packed = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8)
        n_px = self.width * self.height
        bits = np.unpackbits(packed)[:n_px]
        return (bits.reshape((self.height, self.width)) * np.uint8(255)).astype(np.uint8)

    def get_key_flag(self, frame_idx: int, *, obj_id: int = 1) -> KeyFlag | None:
        _validate_obj_id(obj_id)
        with self._lock:
            return self._states.get((obj_id, frame_idx))

    def list_states(self, *, obj_id: int = 1) -> dict[int, KeyFlag]:
        """Key flags for one object as ``{frame: flag}`` (obj 1 by default)."""
        _validate_obj_id(obj_id)
        with self._lock:
            return {frame: flag for (obj, frame), flag in self._states.items() if obj == obj_id}

    def list_obj_ids(self) -> list[int]:
        """Sorted obj_ids with stored data; ``[1]`` for an empty store."""
        with self._lock:
            ids = self._obj_ids_locked()
            return ids if ids else [1]

    def put_alpha(self, frame_idx: int, alpha_u8: NDArray[np.uint8], *, obj_id: int = 1) -> None:
        """Store lossless 8-bit soft alpha ``(H, W)`` for ``frame_idx`` (docs/04 §4)."""
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            raise BadInputError(f"frame_idx must be >= 0, got {frame_idx}")
        if alpha_u8.shape != (self.height, self.width):
            raise BadInputError(
                f"Alpha shape mismatch: expected {(self.height, self.width)}, got {alpha_u8.shape}"
            )
        ok, buf = cv2.imencode(".png", np.ascontiguousarray(alpha_u8, dtype=np.uint8))
        if not ok:
            raise BadInputError("Failed to encode soft alpha PNG")
        blob = bytes(buf.tobytes())
        with self._lock:
            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, alpha=True, obj_id=obj_id)
            frames[frame_idx] = ("ai", blob)
            self._alpha_frames.add((obj_id, frame_idx))
            self._write_chunk_map(cid, frames, alpha=True, obj_id=obj_id)

    def get_alpha(self, frame_idx: int, *, obj_id: int = 1) -> NDArray[np.uint8] | None:
        """Load lossless 8-bit soft alpha ``(H, W)`` uint8 for ``frame_idx``, or ``None``."""
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            return None
        with self._lock:
            if (obj_id, frame_idx) not in self._alpha_frames:
                return None
            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, alpha=True, obj_id=obj_id)
            entry = frames.get(frame_idx)
            if entry is None:
                return None
            _kflag, blob = entry
        arr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.shape != (self.height, self.width):
            return None
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def has_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        _validate_obj_id(obj_id)
        with self._lock:
            return (obj_id, frame_idx) in self._alpha_frames

    def put_alphas_batch(self, items: dict[int, NDArray[np.uint8]], *, obj_id: int = 1) -> int:
        """Store multiple 720p proxy soft alphas in one atomic write per touched chunk."""
        _validate_obj_id(obj_id)
        if not items:
            return 0
        encoded_by_chunk: dict[int, list[tuple[int, bytes]]] = {}
        for fidx, alpha_u8 in items.items():
            if fidx < 0:
                raise BadInputError(f"frame_idx must be >= 0, got {fidx}")
            if alpha_u8.shape != (self.height, self.width):
                raise BadInputError(
                    f"Alpha shape mismatch: expected {(self.height, self.width)}, "
                    f"got {alpha_u8.shape}"
                )
            ok, buf = cv2.imencode(
                ".png",
                np.ascontiguousarray(alpha_u8, dtype=np.uint8),
                [cv2.IMWRITE_PNG_COMPRESSION, 3],
            )
            if not ok:
                raise BadInputError("Failed to encode soft alpha PNG")
            encoded_by_chunk.setdefault(self._chunk_id(fidx), []).append(
                (fidx, bytes(buf.tobytes()))
            )
        with self._lock:
            written = 0
            for cid, entries in encoded_by_chunk.items():
                frames = self._read_chunk_map(cid, alpha=True, obj_id=obj_id)
                for fidx, blob in entries:
                    frames[fidx] = ("ai", blob)
                    self._alpha_frames.add((obj_id, fidx))
                    written += 1
                self._write_chunk_map(cid, frames, alpha=True, save_index=False, obj_id=obj_id)
            self._save_index()
            return written

    def _encode_crop_alpha_blob(self, entry: CropAlphaEntry) -> bytes:
        arr = np.ascontiguousarray(entry.alpha_u8, dtype=np.uint8)
        if arr.ndim != 2:
            raise BadInputError(f"Crop alpha must be 2D, got {arr.shape}")
        ch, cw = int(arr.shape[0]), int(arr.shape[1])
        x0, y0, x1, y1 = entry.crop_box
        ok, buf = cv2.imencode(".png", arr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise BadInputError("Failed to encode crop alpha PNG")
        hdr = _CROP_ALPHA_HDR.pack(x0, y0, x1, y1, entry.full_w, entry.full_h, cw, ch)
        return hdr + bytes(buf.tobytes())

    def _decode_crop_alpha_blob(self, blob: bytes) -> CropAlphaEntry | None:
        if len(blob) < _CROP_ALPHA_HDR.size:
            return None
        x0, y0, x1, y1, full_w, full_h, cw, ch = _CROP_ALPHA_HDR.unpack_from(blob, 0)
        png_bytes = blob[_CROP_ALPHA_HDR.size :]
        arr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None or arr.shape != (ch, cw):
            return None
        return CropAlphaEntry(
            alpha_u8=np.ascontiguousarray(arr, dtype=np.uint8),
            crop_box=(x0, y0, x1, y1),
            full_w=full_w,
            full_h=full_h,
        )

    def put_crop_alpha(
        self,
        frame_idx: int,
        alpha_crop_u8: NDArray[np.uint8],
        crop_box: tuple[int, int, int, int],
        full_w: int,
        full_h: int,
        *,
        obj_id: int = 1,
    ) -> None:
        """Store native crop-resolution soft alpha + CropBox for full-res export (v0.2-B)."""
        _validate_obj_id(obj_id)
        self.put_crop_alphas_batch(
            {
                frame_idx: CropAlphaEntry(
                    alpha_u8=alpha_crop_u8,
                    crop_box=crop_box,
                    full_w=full_w,
                    full_h=full_h,
                )
            },
            obj_id=obj_id,
        )

    def put_crop_alphas_batch(self, items: dict[int, CropAlphaEntry], *, obj_id: int = 1) -> int:
        """Store multiple native crop-resolution soft alphas in one atomic write per chunk."""
        _validate_obj_id(obj_id)
        if not items:
            return 0
        encoded_by_chunk: dict[int, list[tuple[int, bytes]]] = {}
        for fidx, entry in items.items():
            if fidx < 0:
                raise BadInputError(f"frame_idx must be >= 0, got {fidx}")
            encoded_by_chunk.setdefault(self._chunk_id(fidx), []).append(
                (fidx, self._encode_crop_alpha_blob(entry))
            )
        with self._lock:
            written = 0
            for cid, entries in encoded_by_chunk.items():
                frames = self._read_chunk_map(cid, crop_alpha=True, obj_id=obj_id)
                for fidx, blob in entries:
                    frames[fidx] = ("ai", blob)
                    self._crop_alpha_frames.add((obj_id, fidx))
                    written += 1
                self._write_chunk_map(cid, frames, crop_alpha=True, save_index=False, obj_id=obj_id)
            self._save_index()
            return written

    def get_crop_alpha(self, frame_idx: int, *, obj_id: int = 1) -> CropAlphaEntry | None:
        """Load native crop-resolution soft alpha + CropBox for ``frame_idx``, or ``None``."""
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            return None
        with self._lock:
            if (obj_id, frame_idx) not in self._crop_alpha_frames:
                return None
            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, crop_alpha=True, obj_id=obj_id)
            entry = frames.get(frame_idx)
            if entry is None:
                return None
            _kflag, blob = entry
        return self._decode_crop_alpha_blob(blob)

    def has_crop_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        _validate_obj_id(obj_id)
        with self._lock:
            return (obj_id, frame_idx) in self._crop_alpha_frames

    def delete_crop_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        """Invalidate stored crop-resolution alpha for ``frame_idx``."""
        _validate_obj_id(obj_id)
        with self._lock:
            if (obj_id, frame_idx) not in self._crop_alpha_frames:
                return False
            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, crop_alpha=True, obj_id=obj_id)
            removed = frames.pop(frame_idx, None) is not None
            self._crop_alpha_frames.discard((obj_id, frame_idx))
            if removed:
                if frames:
                    self._write_chunk_map(cid, frames, crop_alpha=True, obj_id=obj_id)
                else:
                    path = self._crop_alpha_chunk_path(cid, obj_id)
                    path.unlink(missing_ok=True)
                    self._chunk_hashes.pop(path.name, None)
                    self._evict_chunk_cache(kind="crop", obj_id=obj_id, chunk_id=cid)
                    self._save_index()
            else:
                self._save_index()
            return True

    def delete_mask(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        """Delete stored binary mask and soft alpha for ``frame_idx``."""
        _validate_obj_id(obj_id)
        return self.delete_frames_batch((frame_idx,), obj_id=obj_id) > 0

    def delete_frames_batch(self, frame_indices: Iterable[int], *, obj_id: int = 1) -> int:
        """Delete binary masks and soft alpha for ``frame_indices`` in one batched pass."""
        _validate_obj_id(obj_id)
        by_chunk: dict[int, list[int]] = {}
        for fidx in frame_indices:
            if fidx >= 0:
                by_chunk.setdefault(self._chunk_id(fidx), []).append(fidx)
        if not by_chunk:
            return 0

        with self._lock:
            removed_frames: set[int] = set()
            index_dirty = False

            for cid, f_list in by_chunk.items():
                mask_targets = [f for f in f_list if (obj_id, f) in self._states]
                if mask_targets:
                    frames = self._read_chunk_map(cid, alpha=False, obj_id=obj_id)
                    for f in mask_targets:
                        if frames.pop(f, None) is not None or (obj_id, f) in self._states:
                            removed_frames.add(f)
                        self._states.pop((obj_id, f), None)
                    if frames:
                        self._write_chunk_map(
                            cid, frames, alpha=False, save_index=False, obj_id=obj_id
                        )
                    else:
                        path = self._chunk_path(cid, obj_id)
                        path.unlink(missing_ok=True)
                        self._chunk_hashes.pop(path.name, None)
                        self._evict_chunk_cache(kind="mask", obj_id=obj_id, chunk_id=cid)
                    index_dirty = True

                alpha_targets = [f for f in f_list if (obj_id, f) in self._alpha_frames]
                if alpha_targets:
                    a_frames = self._read_chunk_map(cid, alpha=True, obj_id=obj_id)
                    for f in alpha_targets:
                        if a_frames.pop(f, None) is not None or (obj_id, f) in self._alpha_frames:
                            removed_frames.add(f)
                        self._alpha_frames.discard((obj_id, f))
                    if a_frames:
                        self._write_chunk_map(
                            cid, a_frames, alpha=True, save_index=False, obj_id=obj_id
                        )
                    else:
                        a_path = self._alpha_chunk_path(cid, obj_id)
                        a_path.unlink(missing_ok=True)
                        self._chunk_hashes.pop(a_path.name, None)
                        self._evict_chunk_cache(kind="alpha", obj_id=obj_id, chunk_id=cid)
                    index_dirty = True

                crop_targets = [f for f in f_list if (obj_id, f) in self._crop_alpha_frames]
                if crop_targets:
                    c_frames = self._read_chunk_map(cid, crop_alpha=True, obj_id=obj_id)
                    for f in crop_targets:
                        if (
                            c_frames.pop(f, None) is not None
                            or (obj_id, f) in self._crop_alpha_frames
                        ):
                            removed_frames.add(f)
                        self._crop_alpha_frames.discard((obj_id, f))
                    if c_frames:
                        self._write_chunk_map(
                            cid, c_frames, crop_alpha=True, save_index=False, obj_id=obj_id
                        )
                    else:
                        c_path = self._crop_alpha_chunk_path(cid, obj_id)
                        c_path.unlink(missing_ok=True)
                        self._chunk_hashes.pop(c_path.name, None)
                        self._evict_chunk_cache(kind="crop", obj_id=obj_id, chunk_id=cid)
                    index_dirty = True

            if index_dirty:
                self._save_index()
            return len(removed_frames)

    def get_masks_in_range(
        self, start_frame: int, end_frame: int, *, obj_id: int = 1
    ) -> dict[int, NDArray[np.uint8]]:
        """Load all stored binary masks in ``[start_frame, end_frame]``, reading each chunk once."""
        _validate_obj_id(obj_id)
        lo = max(0, start_frame)
        if end_frame < lo:
            return {}
        # Collect compressed blobs under the lock; zlib-decode strictly outside it.
        blobs: list[tuple[int, bytes]] = []
        with self._lock:
            by_chunk: dict[int, list[int]] = {}
            for fidx in range(lo, end_frame + 1):
                if (obj_id, fidx) in self._states:
                    by_chunk.setdefault(self._chunk_id(fidx), []).append(fidx)
            for cid, f_list in by_chunk.items():
                frames = self._read_chunk_map(cid, alpha=False, obj_id=obj_id)
                for fidx in f_list:
                    entry = frames.get(fidx)
                    if entry is not None:
                        blobs.append((fidx, entry[1]))
        result: dict[int, NDArray[np.uint8]] = {}
        n_px = self.width * self.height
        for fidx, compressed in blobs:
            packed = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8)
            bits = np.unpackbits(packed)[:n_px]
            result[fidx] = (bits.reshape((self.height, self.width)) * np.uint8(255)).astype(
                np.uint8
            )
        return result

    def put_masks_batch(
        self,
        items: dict[int, tuple[NDArray[np.uint8], KeyFlag]],
        *,
        force: bool = False,
        delete_alpha: bool = False,
        obj_id: int = 1,
    ) -> int:
        """Store multiple binary masks in one batched write per touched chunk."""
        _validate_obj_id(obj_id)
        if not items:
            return 0
        compressed_items: list[tuple[int, bytes, KeyFlag]] = []
        for fidx, (mask_u8, kflag) in items.items():
            if fidx < 0:
                raise BadInputError(f"frame_idx must be >= 0, got {fidx}")
            if mask_u8.shape != (self.height, self.width):
                raise BadInputError(
                    f"Mask shape mismatch: expected {(self.height, self.width)}, "
                    f"got {mask_u8.shape}"
                )
            packed = np.packbits((mask_u8 > 127).astype(np.uint8).ravel()).tobytes()
            compressed_items.append((fidx, zlib.compress(packed, level=6), kflag))
        with self._lock:
            by_chunk: dict[int, list[tuple[int, bytes, KeyFlag]]] = {}
            for fidx, compressed, kflag in compressed_items:
                if not force and kflag == "ai" and self._states.get((obj_id, fidx)) == "locked":
                    continue
                by_chunk.setdefault(self._chunk_id(fidx), []).append((fidx, compressed, kflag))
            if not by_chunk:
                return 0

            written = 0
            alpha_to_delete: dict[int, list[int]] = {}
            for cid, entries in by_chunk.items():
                frames = self._read_chunk_map(cid, alpha=False, obj_id=obj_id)
                for fidx, compressed, kflag in entries:
                    frames[fidx] = (kflag, compressed)
                    self._states[(obj_id, fidx)] = kflag
                    written += 1
                    if delete_alpha and (
                        (obj_id, fidx) in self._alpha_frames
                        or (obj_id, fidx) in self._crop_alpha_frames
                    ):
                        alpha_to_delete.setdefault(cid, []).append(fidx)
                self._write_chunk_map(cid, frames, alpha=False, save_index=False, obj_id=obj_id)

            for cid, f_list in alpha_to_delete.items():
                a_frames = self._read_chunk_map(cid, alpha=True, obj_id=obj_id)
                for fidx in f_list:
                    a_frames.pop(fidx, None)
                    self._alpha_frames.discard((obj_id, fidx))
                if a_frames:
                    self._write_chunk_map(
                        cid, a_frames, alpha=True, save_index=False, obj_id=obj_id
                    )
                else:
                    a_path = self._alpha_chunk_path(cid, obj_id)
                    a_path.unlink(missing_ok=True)
                    self._chunk_hashes.pop(a_path.name, None)
                    self._evict_chunk_cache(kind="alpha", obj_id=obj_id, chunk_id=cid)

                c_frames = self._read_chunk_map(cid, crop_alpha=True, obj_id=obj_id)
                for fidx in f_list:
                    c_frames.pop(fidx, None)
                    self._crop_alpha_frames.discard((obj_id, fidx))
                if c_frames:
                    self._write_chunk_map(
                        cid, c_frames, crop_alpha=True, save_index=False, obj_id=obj_id
                    )
                else:
                    c_path = self._crop_alpha_chunk_path(cid, obj_id)
                    c_path.unlink(missing_ok=True)
                    self._chunk_hashes.pop(c_path.name, None)
                    self._evict_chunk_cache(kind="crop", obj_id=obj_id, chunk_id=cid)

            self._save_index()
            return written

    def delete_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        """Invalidate stored soft alpha (proxy + crop) for ``frame_idx``."""
        _validate_obj_id(obj_id)
        with self._lock:
            removed_crop = self.delete_crop_alpha(frame_idx, obj_id=obj_id)
            if (obj_id, frame_idx) not in self._alpha_frames:
                return removed_crop
            cid = self._chunk_id(frame_idx)
            frames = self._read_chunk_map(cid, alpha=True, obj_id=obj_id)
            removed = frames.pop(frame_idx, None) is not None
            self._alpha_frames.discard((obj_id, frame_idx))
            if removed:
                if frames:
                    self._write_chunk_map(cid, frames, alpha=True, obj_id=obj_id)
                else:
                    path = self._alpha_chunk_path(cid, obj_id)
                    path.unlink(missing_ok=True)
                    self._chunk_hashes.pop(path.name, None)
                    self._evict_chunk_cache(kind="alpha", obj_id=obj_id, chunk_id=cid)
                    self._save_index()
            else:
                self._save_index()
            return True

    def _chunk_files_for(self, obj_id: int | None, *, kinds: tuple[str, ...]) -> list[Path]:
        """Chunk files for ``obj_id`` (``None`` = all) among ``kinds`` prefixes."""
        files: list[Path] = []
        for p in self.masks_dir.glob("*.vmk"):
            if not any(p.name.startswith(prefix) for prefix in kinds):
                continue
            if obj_id is not None and self._obj_id_from_chunk_name(p.name) != obj_id:
                continue
            files.append(p)
        return files

    def clear_alpha(self, *, obj_id: int | None = None) -> None:
        """Clear soft+crop alpha chunks (one object, or all when ``obj_id=None``)."""
        if obj_id is not None:
            _validate_obj_id(obj_id)
        with self._lock:
            for p in self._chunk_files_for(obj_id, kinds=("alpha_chunk_", "crop_alpha_chunk_")):
                p.unlink(missing_ok=True)
                self._chunk_hashes.pop(p.name, None)
            if obj_id is None:
                self._alpha_frames.clear()
                self._crop_alpha_frames.clear()
                self._evict_chunk_cache(kind="alpha")
                self._evict_chunk_cache(kind="crop")
            else:
                self._alpha_frames = {ref for ref in self._alpha_frames if ref[0] != obj_id}
                self._crop_alpha_frames = {
                    ref for ref in self._crop_alpha_frames if ref[0] != obj_id
                }
                self._evict_chunk_cache(kind="alpha", obj_id=obj_id)
                self._evict_chunk_cache(kind="crop", obj_id=obj_id)
            self._save_index()

    def clear(self, *, obj_id: int | None = None) -> None:
        """Clear all chunks (one object, or all when ``obj_id=None``; legacy default)."""
        if obj_id is not None:
            _validate_obj_id(obj_id)
        with self._lock:
            for p in self._chunk_files_for(
                obj_id, kinds=("chunk_", "alpha_chunk_", "crop_alpha_chunk_")
            ):
                p.unlink(missing_ok=True)
                self._chunk_hashes.pop(p.name, None)
            if obj_id is None:
                self._chunk_hashes.clear()
                self._states.clear()
                self._alpha_frames.clear()
                self._crop_alpha_frames.clear()
                self._chunk_cache.clear()
            else:
                self._states = {k: v for k, v in self._states.items() if k[0] != obj_id}
                self._alpha_frames = {ref for ref in self._alpha_frames if ref[0] != obj_id}
                self._crop_alpha_frames = {
                    ref for ref in self._crop_alpha_frames if ref[0] != obj_id
                }
                self._evict_chunk_cache(obj_id=obj_id)
            self._save_index()

    def delete_object(self, obj_id: int) -> int:
        """Delete every chunk/state for ``obj_id``; returns distinct frames removed."""
        _validate_obj_id(obj_id)
        with self._lock:
            removed = {frame for (obj, frame) in self._states if obj == obj_id}
            removed.update(frame for (obj, frame) in self._alpha_frames if obj == obj_id)
            removed.update(frame for (obj, frame) in self._crop_alpha_frames if obj == obj_id)
            self.clear(obj_id=obj_id)
            return len(removed)

    def get_combined_alpha(
        self, frame_idx: int, obj_ids: Iterable[int] | None = None
    ) -> NDArray[np.uint8] | None:
        """Union (per-pixel ``np.maximum``) of soft alphas across ``obj_ids``.

        Per object, soft alpha wins; a stored binary mask is the ``0/255``
        fallback. Objects with neither contribute nothing; ``None`` when no
        listed object has data for ``frame_idx``. ``obj_ids=None`` = all stored.
        """
        ids = list(obj_ids) if obj_ids is not None else self.list_obj_ids()
        for oid in ids:
            _validate_obj_id(oid)
        combined: NDArray[np.uint8] | None = None
        for oid in ids:
            alpha = self.get_alpha(frame_idx, obj_id=oid)
            if alpha is None:
                alpha = self.get_mask(frame_idx, obj_id=oid)
            if alpha is None:
                continue
            combined = alpha if combined is None else np.maximum(combined, alpha)
        return None if combined is None else np.ascontiguousarray(combined, dtype=np.uint8)

    def invalidate_if_key_changed(self, new_cache_key: str) -> bool:
        """Clear stored chunks if ``new_cache_key`` differs from the current key."""
        with self._lock:
            if new_cache_key == self._cache_key:
                return False
            self._cache_key = new_cache_key
            self.clear()
            return True

    def disk_usage_bytes(self, *, obj_id: int | None = None) -> int:
        """Bytes on disk in the masks dir (one object's chunks, or all if ``None``)."""
        if obj_id is not None:
            _validate_obj_id(obj_id)
        with self._lock:
            if obj_id is None:
                return sum(p.stat().st_size for p in self.masks_dir.iterdir() if p.is_file())
            paths = self._chunk_files_for(
                obj_id, kinds=("chunk_", "alpha_chunk_", "crop_alpha_chunk_")
            )
            return sum(p.stat().st_size for p in paths)
