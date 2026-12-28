"""Ephemeral session mask store with temporal-delta chunk compression (M3-06, docs/04 §4).

Stores proxy-resolution binary masks in ``<session_dir>/masks/chunk_<k>.vmk``
using atomic writes, SHA-256 integrity checks, ``ai`` vs ``locked`` key flags
(FR-C04), and content-keyed cache invalidation.

Soft alpha chunks use lossless temporal-delta + zlib chunk compression
(``CODEC_ALPHA_DELTA_ZLIB`` / ``CODEC_CROP_ALPHA_DELTA_ZLIB``) while remaining
backward-compatible with legacy per-frame PNG chunks. When only crop-resolution
soft alpha is stored for a frame, :meth:`MaskStore.get_alpha` synthesizes the
proxy-resolution alpha on the fly so callers do not need to duplicate both
streams on disk.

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
import os
import struct
import threading
import zlib
from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from stridit.core.atomic import atomic_write_bytes, atomic_write_text, unlink_with_retry
from stridit.core.errors import BadInputError

logger = logging.getLogger(__name__)

VMK_MAGIC = b"VMK1"
CODEC_PACKBITS_ZLIB = 1
CODEC_ALPHA_PNG = 2
CODEC_CROP_ALPHA_PNG = 3
CODEC_ALPHA_DELTA_ZLIB = 4
CODEC_CROP_ALPHA_DELTA_ZLIB = 5
_VMK_HEADER = struct.Struct("<4sIIIIB")
_CROP_ALPHA_HDR = struct.Struct("<IIIIIIII")
_DELTA_FRAME_HDR = struct.Struct("<I")
_DELTA_CROP_HDR = struct.Struct("<IIIIIIIIB")
DEFAULT_CHUNK_SIZE = 32
DEFAULT_CHUNK_CACHE_SIZE = 64
DEFAULT_ALPHA_CACHE_MAX_BYTES = 128 * 1024 * 1024
INDEX_FILENAME = "index.json"
INDEX_VERSION = 3

ChannelKind = Literal["mask", "alpha", "crop"]
KeyFlag = Literal["ai", "locked"]
_FLAG_NONE = 0
_FLAG_AI = 1
_FLAG_LOCKED = 2


@dataclass(frozen=True)
class _ChannelSpec:
    kind: ChannelKind
    prefix: str
    write_codec: int
    read_codecs: frozenset[int]


_CHANNELS: dict[ChannelKind, _ChannelSpec] = {
    "mask": _ChannelSpec(
        kind="mask",
        prefix="chunk",
        write_codec=CODEC_PACKBITS_ZLIB,
        read_codecs=frozenset({CODEC_PACKBITS_ZLIB}),
    ),
    "alpha": _ChannelSpec(
        kind="alpha",
        prefix="alpha_chunk",
        write_codec=CODEC_ALPHA_DELTA_ZLIB,
        read_codecs=frozenset({CODEC_ALPHA_PNG, CODEC_ALPHA_DELTA_ZLIB}),
    ),
    "crop": _ChannelSpec(
        kind="crop",
        prefix="crop_alpha_chunk",
        write_codec=CODEC_CROP_ALPHA_DELTA_ZLIB,
        read_codecs=frozenset({CODEC_CROP_ALPHA_PNG, CODEC_CROP_ALPHA_DELTA_ZLIB}),
    ),
}


def _validate_obj_id(obj_id: int) -> int:
    if not isinstance(obj_id, int) or isinstance(obj_id, bool) or obj_id < 1:
        raise BadInputError(f"obj_id must be >= 1, got {obj_id!r}")
    return obj_id


def pack_binary_mask(mask_u8: NDArray[np.uint8]) -> bytes:
    """Pack a binary ``(H, W)`` uint8 mask into packbits+zlib bytes."""
    packed = np.packbits(mask_u8 > 127).tobytes()
    return zlib.compress(packed, level=1)


def unpack_binary_mask(compressed: bytes, width: int, height: int) -> NDArray[np.uint8]:
    """Unpack packbits+zlib bytes into a contiguous ``(height, width)`` uint8 ``0/255`` mask."""
    packed = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8)
    bits = np.unpackbits(packed)[: width * height]
    bits *= np.uint8(255)
    return np.ascontiguousarray(bits.reshape((height, width)), dtype=np.uint8)


@dataclass(frozen=True)
class CropAlphaEntry:
    """Native crop-resolution soft alpha + full-res bounding box for lossless export (v0.2-B)."""

    alpha_u8: NDArray[np.uint8]
    crop_box: tuple[int, int, int, int]
    full_w: int
    full_h: int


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
    if codec_id == CODEC_ALPHA_DELTA_ZLIB:
        return _encode_alpha_delta_chunk(start_frame, count, w, h, frames)
    if codec_id == CODEC_CROP_ALPHA_DELTA_ZLIB:
        return _encode_crop_alpha_delta_chunk(start_frame, count, w, h, frames)

    parts: list[bytes] = [_VMK_HEADER.pack(VMK_MAGIC, start_frame, count, w, h, codec_id)]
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


def _encode_alpha_delta_chunk(
    start_frame: int,
    count: int,
    w: int,
    h: int,
    frames: dict[int, tuple[KeyFlag, bytes]],
) -> bytes:
    """Temporal-delta + single-stream streaming zlib chunk for proxy-resolution soft alpha."""
    comp = zlib.compressobj(level=1)
    out_parts: list[bytes] = [
        _VMK_HEADER.pack(VMK_MAGIC, start_frame, count, w, h, CODEC_ALPHA_DELTA_ZLIB)
    ]
    prev: NDArray[np.uint8] | None = None
    expected_bytes = w * h
    for fidx in sorted(frames):
        _kflag, raw_alpha = frames[fidx]
        arr = np.frombuffer(raw_alpha, dtype=np.uint8)
        if arr.size != expected_bytes:
            raise ValueError(
                f"Alpha raw payload mismatch: expected {expected_bytes}, got {arr.size}"
            )
        c1 = comp.compress(_DELTA_FRAME_HDR.pack(fidx))
        if c1:
            out_parts.append(c1)
        if prev is None:
            c2 = comp.compress(raw_alpha)
        else:
            c2 = comp.compress(np.subtract(arr, prev, dtype=np.uint8).tobytes())
        if c2:
            out_parts.append(c2)
        prev = arr
    tail = comp.flush()
    if tail:
        out_parts.append(tail)
    return b"".join(out_parts)


def _decode_alpha_delta_chunk(payload: bytes, w: int, h: int) -> dict[int, tuple[KeyFlag, bytes]]:
    raw = zlib.decompress(payload)
    frame_bytes = w * h
    step = _DELTA_FRAME_HDR.size + frame_bytes
    if frame_bytes <= 0 or len(raw) % step != 0:
        raise ValueError("Corrupt alpha delta chunk payload")
    frames: dict[int, tuple[KeyFlag, bytes]] = {}
    prev: NDArray[np.uint8] | None = None
    pos = 0
    while pos < len(raw):
        (fidx,) = _DELTA_FRAME_HDR.unpack_from(raw, pos)
        pos += _DELTA_FRAME_HDR.size
        chunk_arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=pos)
        pos += frame_bytes
        cur = chunk_arr.copy() if prev is None else np.add(prev, chunk_arr, dtype=np.uint8)
        frames[fidx] = ("ai", cur.tobytes())
        prev = cur
    return frames


def _encode_crop_alpha_delta_chunk(
    start_frame: int,
    count: int,
    w: int,
    h: int,
    frames: dict[int, tuple[KeyFlag, bytes]],
) -> bytes:
    """Temporal-delta + streaming zlib chunk for native crop-resolution soft alpha."""
    comp = zlib.compressobj(level=1)
    out_parts: list[bytes] = [
        _VMK_HEADER.pack(VMK_MAGIC, start_frame, count, w, h, CODEC_CROP_ALPHA_DELTA_ZLIB)
    ]
    prev_arr: NDArray[np.uint8] | None = None
    prev_shape: tuple[int, int] | None = None
    hdr_sz = _CROP_ALPHA_HDR.size
    for fidx in sorted(frames):
        _kflag, blob = frames[fidx]
        if len(blob) < hdr_sz:
            raise ValueError("Crop alpha blob truncated")
        x0, y0, x1, y1, full_w, full_h, cw, ch = _CROP_ALPHA_HDR.unpack_from(blob, 0)
        nbytes = cw * ch
        if len(blob) - hdr_sz != nbytes:
            raise ValueError(
                f"Crop alpha size mismatch: expected {nbytes}, got {len(blob) - hdr_sz}"
            )
        arr = np.frombuffer(blob, dtype=np.uint8, count=nbytes, offset=hdr_sz)
        if prev_arr is not None and prev_shape == (ch, cw):
            is_delta = 1
            encoded_pixels: bytes | memoryview = np.subtract(
                arr, prev_arr, dtype=np.uint8
            ).tobytes()
        else:
            is_delta = 0
            encoded_pixels = memoryview(blob)[hdr_sz:]
        c1 = comp.compress(_DELTA_FRAME_HDR.pack(fidx))
        if c1:
            out_parts.append(c1)
        c2 = comp.compress(_DELTA_CROP_HDR.pack(x0, y0, x1, y1, full_w, full_h, cw, ch, is_delta))
        if c2:
            out_parts.append(c2)
        c3 = comp.compress(encoded_pixels)
        if c3:
            out_parts.append(c3)
        prev_arr = arr
        prev_shape = (ch, cw)
    tail = comp.flush()
    if tail:
        out_parts.append(tail)
    return b"".join(out_parts)


def _decode_crop_alpha_delta_chunk(payload: bytes) -> dict[int, tuple[KeyFlag, bytes]]:
    raw = zlib.decompress(payload)
    frames: dict[int, tuple[KeyFlag, bytes]] = {}
    prev_arr: NDArray[np.uint8] | None = None
    pos = 0
    total = len(raw)
    while pos < total:
        if total - pos < _DELTA_FRAME_HDR.size + _DELTA_CROP_HDR.size:
            raise ValueError("Corrupt crop alpha delta header")
        (fidx,) = _DELTA_FRAME_HDR.unpack_from(raw, pos)
        pos += _DELTA_FRAME_HDR.size
        x0, y0, x1, y1, full_w, full_h, cw, ch, is_delta = _DELTA_CROP_HDR.unpack_from(raw, pos)
        pos += _DELTA_CROP_HDR.size
        nbytes = cw * ch
        if total - pos < nbytes:
            raise ValueError("Corrupt crop alpha delta payload")
        arr = np.frombuffer(raw, dtype=np.uint8, count=nbytes, offset=pos)
        pos += nbytes
        if is_delta:
            if prev_arr is None or prev_arr.size != nbytes:
                raise ValueError("Invalid crop alpha delta reference")
            cur = np.add(prev_arr, arr, dtype=np.uint8)
        else:
            cur = arr.copy()
        hdr = _CROP_ALPHA_HDR.pack(x0, y0, x1, y1, full_w, full_h, cw, ch)
        frames[fidx] = ("ai", hdr + cur.tobytes())
        prev_arr = cur
    return frames


def _decode_chunk(
    raw: bytes,
    *,
    expected_codec: int | frozenset[int] = CODEC_PACKBITS_ZLIB,
) -> tuple[int, int, int, int, int, dict[int, tuple[KeyFlag, bytes]]]:
    header_size = _VMK_HEADER.size
    if len(raw) < header_size:
        raise ValueError("VMK chunk truncated in header")
    magic, start_frame, count, w, h, codec_id = _VMK_HEADER.unpack_from(raw, 0)
    allowed = (
        expected_codec if isinstance(expected_codec, frozenset) else frozenset({expected_codec})
    )
    if magic != VMK_MAGIC or codec_id not in allowed:
        raise ValueError(f"Unsupported VMK header: magic={magic!r}, codec={codec_id}")

    if codec_id == CODEC_ALPHA_DELTA_ZLIB:
        try:
            frames = _decode_alpha_delta_chunk(raw[header_size:], w, h)
        except zlib.error as exc:
            raise ValueError(f"Corrupt zlib stream: {exc}") from exc
        return start_frame, count, w, h, codec_id, frames

    if codec_id == CODEC_CROP_ALPHA_DELTA_ZLIB:
        try:
            frames = _decode_crop_alpha_delta_chunk(raw[header_size:])
        except zlib.error as exc:
            raise ValueError(f"Corrupt zlib stream: {exc}") from exc
        return start_frame, count, w, h, codec_id, frames

    pos = header_size
    if len(raw) < pos + count + (4 * count):
        raise ValueError("VMK chunk truncated in table")
    flags = raw[pos : pos + count]
    pos += count
    lengths = struct.unpack(f"<{count}I", raw[pos : pos + (4 * count)])
    pos += 4 * count

    frames = {}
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
    return start_frame, count, w, h, codec_id, frames


def _synthesize_proxy_alpha_from_crop(
    entry: CropAlphaEntry, proxy_w: int, proxy_h: int
) -> NDArray[np.uint8]:
    """Paste a native crop-resolution alpha into a proxy ``(proxy_h, proxy_w)`` canvas."""
    out = np.zeros((proxy_h, proxy_w), dtype=np.uint8)
    if entry.full_w <= 0 or entry.full_h <= 0:
        return out
    x0, y0, x1, y1 = entry.crop_box
    sx = proxy_w / float(entry.full_w)
    sy = proxy_h / float(entry.full_h)
    px0 = max(0, min(proxy_w, int(round(x0 * sx))))
    py0 = max(0, min(proxy_h, int(round(y0 * sy))))
    px1 = max(px0, min(proxy_w, int(round(x1 * sx))))
    py1 = max(py0, min(proxy_h, int(round(y1 * sy))))
    tw = px1 - px0
    th = py1 - py0
    if tw <= 0 or th <= 0:
        return out
    arr = entry.alpha_u8
    if arr.shape != (th, tw):
        interp = cv2.INTER_AREA if (arr.shape[0] > th or arr.shape[1] > tw) else cv2.INTER_LINEAR
        arr = np.asarray(cv2.resize(arr, (tw, th), interpolation=interp), dtype=np.uint8)
    out[py0:py1, px0:px1] = arr
    return out


def _encode_frame_refs_rle(refs: set[tuple[int, int]]) -> dict[str, list[list[int]]]:
    by_obj: dict[int, list[int]] = {}
    for oid, fidx in refs:
        by_obj.setdefault(oid, []).append(fidx)
    out: dict[str, list[list[int]]] = {}
    for oid in sorted(by_obj):
        frames = sorted(by_obj[oid])
        runs: list[list[int]] = []
        start = prev = frames[0]
        for f in frames[1:]:
            if f == prev + 1:
                prev = f
            else:
                runs.append([start, prev])
                start = prev = f
        runs.append([start, prev])
        out[str(oid)] = runs
    return out


def _encode_states_rle(
    states: dict[tuple[int, int], KeyFlag],
) -> dict[str, list[list[int | str]]]:
    by_obj: dict[int, list[tuple[int, KeyFlag]]] = {}
    for (oid, fidx), flag in states.items():
        by_obj.setdefault(oid, []).append((fidx, flag))
    out: dict[str, list[list[int | str]]] = {}
    for oid in sorted(by_obj):
        entries = sorted(by_obj[oid], key=lambda item: item[0])
        runs: list[list[int | str]] = []
        start, flag = entries[0]
        prev = start
        for f, fl in entries[1:]:
            if f == prev + 1 and fl == flag:
                prev = f
            else:
                runs.append([start, prev, flag])
                start = prev = f
                flag = fl
        runs.append([start, prev, flag])
        out[str(oid)] = runs
    return out


def _parse_frame_refs_rle(raw: Any) -> set[tuple[int, int]]:
    refs: set[tuple[int, int]] = set()
    if not isinstance(raw, dict):
        return refs
    for raw_obj, runs in raw.items():
        try:
            obj_id = int(str(raw_obj))
        except ValueError:
            continue
        if obj_id < 1 or not isinstance(runs, list):
            continue
        for run in runs:
            if not isinstance(run, (list, tuple)) or len(run) != 2:
                continue
            r0, r1 = run[0], run[1]
            if isinstance(r0, bool) or isinstance(r1, bool):
                continue
            try:
                s, e = int(r0), int(r1)
            except (TypeError, ValueError):
                continue
            if s < 0 or e < s:
                continue
            for f in range(s, e + 1):
                refs.add((obj_id, f))
    return refs


def _parse_states_rle(raw: Any) -> dict[tuple[int, int], KeyFlag]:
    states: dict[tuple[int, int], KeyFlag] = {}
    if not isinstance(raw, dict):
        return states
    for raw_obj, runs in raw.items():
        try:
            obj_id = int(str(raw_obj))
        except ValueError:
            continue
        if obj_id < 1 or not isinstance(runs, list):
            continue
        for run in runs:
            if not isinstance(run, (list, tuple)) or len(run) != 3:
                continue
            r0, r1, flag = run[0], run[1], run[2]
            if isinstance(r0, bool) or isinstance(r1, bool) or flag not in ("ai", "locked"):
                continue
            try:
                s, e = int(r0), int(r1)
            except (TypeError, ValueError):
                continue
            if s < 0 or e < s:
                continue
            for f in range(s, e + 1):
                states[(obj_id, f)] = flag
    return states


def _chunk_payload_bytes(frames: dict[int, tuple[KeyFlag, bytes]]) -> int:
    return sum(len(blob) for _flag, blob in frames.values())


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
        alpha_cache_max_bytes: int = DEFAULT_ALPHA_CACHE_MAX_BYTES,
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
        self._alpha_cache_max_bytes = max(1, int(alpha_cache_max_bytes))
        self._chunk_hashes: dict[str, str] = {}
        self._states: dict[tuple[int, int], KeyFlag] = {}
        self._nonzero_masks: set[tuple[int, int]] = set()
        self._nonzero_known: bool = True
        self._alpha_frames: set[tuple[int, int]] = set()
        self._crop_alpha_frames: set[tuple[int, int]] = set()
        self._mask_chunk_cache: OrderedDict[
            tuple[ChannelKind, int, int], tuple[int, int, dict[int, tuple[KeyFlag, bytes]]]
        ] = OrderedDict()
        self._alpha_chunk_cache: OrderedDict[
            tuple[ChannelKind, int, int], tuple[int, int, int, dict[int, tuple[KeyFlag, bytes]]]
        ] = OrderedDict()
        self._alpha_cache_bytes: int = 0
        self._lock = threading.RLock()
        self._write_lock = threading.RLock()
        self._revision: int = 0
        self._load_index()

    @property
    def revision(self) -> int:
        """Monotonic counter incremented on every mutation (for external display caches)."""
        with self._lock:
            return self._revision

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
            if isinstance(data.get("states_rle"), dict):
                self._states.update(_parse_states_rle(data.get("states_rle")))
            raw_states = data.get("states")
            if isinstance(raw_states, dict):
                for k, v in raw_states.items():
                    if v not in ("ai", "locked"):
                        continue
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
            self._alpha_frames = _parse_frame_refs_rle(data.get("alpha_frames_rle"))
            self._alpha_frames.update(self._parse_frame_refs(data.get("alpha_frames")))
            self._crop_alpha_frames = _parse_frame_refs_rle(data.get("crop_alpha_frames_rle"))
            self._crop_alpha_frames.update(self._parse_frame_refs(data.get("crop_alpha_frames")))
            if "nonzero_masks_rle" in data or "nonzero_masks" in data:
                self._nonzero_masks = _parse_frame_refs_rle(data.get("nonzero_masks_rle"))
                self._nonzero_masks.update(self._parse_frame_refs(data.get("nonzero_masks")))
                self._nonzero_known = True
            else:
                self._nonzero_known = len(self._states) == 0

    @staticmethod
    def _parse_frame_refs(raw: Any) -> set[tuple[int, int]]:
        """Parse frame refs: legacy ``[frame]`` (obj 1) or v2 ``[[obj, frame]]``."""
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
        with self._write_lock:
            with self._lock:
                payload: dict[str, Any] = {
                    "version": INDEX_VERSION,
                    "width": self.width,
                    "height": self.height,
                    "chunk_size": self.chunk_size,
                    "cache_key": self._cache_key,
                    "obj_ids": self._obj_ids_locked(),
                    "chunks": dict(self._chunk_hashes),
                    "states_rle": _encode_states_rle(self._states),
                    "alpha_frames_rle": _encode_frame_refs_rle(self._alpha_frames),
                    "crop_alpha_frames_rle": _encode_frame_refs_rle(self._crop_alpha_frames),
                }
                if self._nonzero_known:
                    payload["nonzero_masks_rle"] = _encode_frame_refs_rle(self._nonzero_masks)
            text = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
            atomic_write_text(self._index_path, text, encoding="utf-8", fsync=True)

    def _chunk_id(self, frame_idx: int) -> int:
        return frame_idx // self.chunk_size

    @staticmethod
    def _obj_segment(obj_id: int) -> str:
        return "" if obj_id == 1 else f"_obj{obj_id}"

    def _channel_path(self, kind: ChannelKind, chunk_id: int, obj_id: int = 1) -> Path:
        prefix = _CHANNELS[kind].prefix
        return self.masks_dir / f"{prefix}{self._obj_segment(obj_id)}_{chunk_id:04d}.vmk"

    def _evict_chunk_cache(
        self,
        *,
        kind: ChannelKind | None = None,
        obj_id: int | None = None,
        chunk_id: int | None = None,
    ) -> None:
        """Evict matching entries from chunk caches (caller must hold ``_lock``)."""
        if kind is not None and obj_id is not None and chunk_id is not None:
            ckey: tuple[ChannelKind, int, int] = (kind, obj_id, chunk_id)
            if kind == "mask":
                self._mask_chunk_cache.pop(ckey, None)
            else:
                removed = self._alpha_chunk_cache.pop(ckey, None)
                if removed is not None:
                    self._alpha_cache_bytes = max(0, self._alpha_cache_bytes - removed[2])
            return
        if kind is None or kind == "mask":
            to_remove = [
                k
                for k in self._mask_chunk_cache
                if (kind is None or k[0] == kind)
                and (obj_id is None or k[1] == obj_id)
                and (chunk_id is None or k[2] == chunk_id)
            ]
            for k in to_remove:
                self._mask_chunk_cache.pop(k, None)
        if kind is None or kind != "mask":
            to_remove = [
                k
                for k in self._alpha_chunk_cache
                if (kind is None or k[0] == kind)
                and (obj_id is None or k[1] == obj_id)
                and (chunk_id is None or k[2] == chunk_id)
            ]
            for k in to_remove:
                removed = self._alpha_chunk_cache.pop(k, None)
                if removed is not None:
                    self._alpha_cache_bytes = max(0, self._alpha_cache_bytes - removed[2])

    def _clear_all_caches_locked(self) -> None:
        self._mask_chunk_cache.clear()
        self._alpha_chunk_cache.clear()
        self._alpha_cache_bytes = 0

    def _store_chunk_cache(
        self,
        ckey: tuple[ChannelKind, int, int],
        mtime_ns: int,
        size: int,
        frames: dict[int, tuple[KeyFlag, bytes]],
    ) -> None:
        if ckey[0] == "mask":
            self._mask_chunk_cache[ckey] = (mtime_ns, size, dict(frames))
            self._mask_chunk_cache.move_to_end(ckey)
            while len(self._mask_chunk_cache) > DEFAULT_CHUNK_CACHE_SIZE:
                self._mask_chunk_cache.popitem(last=False)
            return
        existing = self._alpha_chunk_cache.pop(ckey, None)
        if existing is not None:
            self._alpha_cache_bytes = max(0, self._alpha_cache_bytes - existing[2])
        payload_bytes = _chunk_payload_bytes(frames)
        self._alpha_chunk_cache[ckey] = (mtime_ns, size, payload_bytes, dict(frames))
        self._alpha_cache_bytes += payload_bytes
        self._alpha_chunk_cache.move_to_end(ckey)
        while self._alpha_cache_bytes > self._alpha_cache_max_bytes and self._alpha_chunk_cache:
            _old_key, old_val = self._alpha_chunk_cache.popitem(last=False)
            self._alpha_cache_bytes = max(0, self._alpha_cache_bytes - old_val[2])

    def _drop_frame_meta_locked(self, kind: ChannelKind, obj_id: int, frame_idx: int) -> None:
        key = (obj_id, frame_idx)
        if kind == "mask":
            self._states.pop(key, None)
            self._nonzero_masks.discard(key)
        elif kind == "alpha":
            self._alpha_frames.discard(key)
        else:
            self._crop_alpha_frames.discard(key)

    def _has_frame_meta_locked(self, kind: ChannelKind, obj_id: int, frame_idx: int) -> bool:
        key = (obj_id, frame_idx)
        if kind == "mask":
            return key in self._states
        if kind == "alpha":
            return key in self._alpha_frames
        return key in self._crop_alpha_frames

    def _discard_corrupt_chunk(
        self,
        kind: ChannelKind,
        chunk_id: int,
        obj_id: int,
        path: Path,
        reason: str,
    ) -> None:
        logger.warning("Corrupt mask chunk %s (%s); discarding", path.name, reason)
        with self._write_lock:
            unlink_with_retry(path)
            with self._lock:
                self._evict_chunk_cache(kind=kind, obj_id=obj_id, chunk_id=chunk_id)
                self._chunk_hashes.pop(path.name, None)
                start = chunk_id * self.chunk_size
                for f in range(start, start + self.chunk_size):
                    self._drop_frame_meta_locked(kind, obj_id, f)
            self._save_index()

    def _normalize_legacy_frames(
        self, kind: ChannelKind, codec_id: int, frames: dict[int, tuple[KeyFlag, bytes]]
    ) -> dict[int, tuple[KeyFlag, bytes]]:
        """Convert legacy per-frame PNG chunk payloads to raw pixels for uniform caching/rewrite."""
        if kind == "alpha" and codec_id == CODEC_ALPHA_PNG:
            converted: dict[int, tuple[KeyFlag, bytes]] = {}
            for fidx, (kflag, blob) in frames.items():
                arr = cv2.imdecode(np.frombuffer(blob, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                if arr is not None and arr.shape == (self.height, self.width):
                    converted[fidx] = (kflag, np.ascontiguousarray(arr, dtype=np.uint8).tobytes())
            return converted
        if kind == "crop" and codec_id == CODEC_CROP_ALPHA_PNG:
            converted = {}
            for fidx, (kflag, blob) in frames.items():
                if len(blob) < _CROP_ALPHA_HDR.size:
                    continue
                x0, y0, x1, y1, full_w, full_h, cw, ch = _CROP_ALPHA_HDR.unpack_from(blob, 0)
                arr = cv2.imdecode(
                    np.frombuffer(blob[_CROP_ALPHA_HDR.size :], dtype=np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                if arr is not None and arr.shape == (ch, cw):
                    hdr = _CROP_ALPHA_HDR.pack(x0, y0, x1, y1, full_w, full_h, cw, ch)
                    raw_px = np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
                    converted[fidx] = (kflag, hdr + raw_px)
            return converted
        return frames

    def _read_channel_chunk(
        self,
        kind: ChannelKind,
        chunk_id: int,
        obj_id: int = 1,
        *,
        copy_dict: bool = False,
    ) -> dict[int, tuple[KeyFlag, bytes]]:
        spec = _CHANNELS[kind]
        path = self._channel_path(kind, chunk_id, obj_id)
        ckey: tuple[ChannelKind, int, int] = (kind, obj_id, chunk_id)
        try:
            st = path.stat()
        except OSError:
            with self._lock:
                self._evict_chunk_cache(kind=kind, obj_id=obj_id, chunk_id=chunk_id)
            return {}
        with self._lock:
            if kind == "mask":
                mc = self._mask_chunk_cache.get(ckey)
                if mc is not None and mc[0] == st.st_mtime_ns and mc[1] == st.st_size:
                    self._mask_chunk_cache.move_to_end(ckey)
                    return dict(mc[2]) if copy_dict else mc[2]
            else:
                ac = self._alpha_chunk_cache.get(ckey)
                if ac is not None and ac[0] == st.st_mtime_ns and ac[1] == st.st_size:
                    self._alpha_chunk_cache.move_to_end(ckey)
                    return dict(ac[3]) if copy_dict else ac[3]
            expected_sha = self._chunk_hashes.get(path.name)
        try:
            raw = path.read_bytes()
        except OSError:
            with self._lock:
                self._evict_chunk_cache(kind=kind, obj_id=obj_id, chunk_id=chunk_id)
            return {}
        actual_sha = hashlib.sha256(raw).hexdigest().upper()
        if expected_sha is not None and actual_sha != expected_sha:
            self._discard_corrupt_chunk(kind, chunk_id, obj_id, path, "SHA-256 mismatch")
            return {}
        try:
            _start, _cnt, w, h, codec_id, frames = _decode_chunk(
                raw, expected_codec=spec.read_codecs
            )
        except ValueError as exc:
            self._discard_corrupt_chunk(kind, chunk_id, obj_id, path, str(exc))
            return {}
        if kind != "crop" and (w, h) != (self.width, self.height):
            with self._lock:
                self._evict_chunk_cache(kind=kind, obj_id=obj_id, chunk_id=chunk_id)
            return {}
        frames = self._normalize_legacy_frames(kind, codec_id, frames)
        with self._lock:
            self._store_chunk_cache(ckey, st.st_mtime_ns, st.st_size, frames)
        return dict(frames) if copy_dict else frames

    def _write_channel_chunk(
        self,
        kind: ChannelKind,
        chunk_id: int,
        frames: dict[int, tuple[KeyFlag, bytes]],
        *,
        save_index: bool = True,
        obj_id: int = 1,
    ) -> None:
        """Encode and atomically persist one chunk without holding ``_lock`` during zlib/write."""
        spec = _CHANNELS[kind]
        start = chunk_id * self.chunk_size
        path = self._channel_path(kind, chunk_id, obj_id)
        raw = _encode_chunk(
            start, self.chunk_size, self.width, self.height, frames, codec_id=spec.write_codec
        )
        digest = hashlib.sha256(raw).hexdigest().upper()
        # Ephemeral session .vmk chunks skip fsync; durable metadata (index.json) fsyncs.
        atomic_write_bytes(path, raw, fsync=False)
        try:
            st: os.stat_result | None = path.stat()
        except OSError:
            st = None
        ckey: tuple[ChannelKind, int, int] = (kind, obj_id, chunk_id)
        with self._lock:
            self._revision += 1
            self._chunk_hashes[path.name] = digest
            if st is None:
                self._evict_chunk_cache(kind=kind, obj_id=obj_id, chunk_id=chunk_id)
            else:
                self._store_chunk_cache(ckey, st.st_mtime_ns, st.st_size, frames)
        if save_index:
            self._save_index()

    def _delete_frames_from_channel(
        self,
        kind: ChannelKind,
        chunk_id: int,
        frame_list: list[int],
        *,
        obj_id: int = 1,
    ) -> set[int]:
        """Remove ``frame_list`` from one channel chunk (caller holds ``_write_lock``)."""
        with self._lock:
            targets = [f for f in frame_list if self._has_frame_meta_locked(kind, obj_id, f)]
        if not targets:
            return set()
        frames = self._read_channel_chunk(kind, chunk_id, obj_id, copy_dict=True)
        removed: set[int] = set()
        with self._lock:
            self._revision += 1
            for f in targets:
                if frames.pop(f, None) is not None or self._has_frame_meta_locked(kind, obj_id, f):
                    removed.add(f)
                self._drop_frame_meta_locked(kind, obj_id, f)
        if frames:
            self._write_channel_chunk(kind, chunk_id, frames, save_index=False, obj_id=obj_id)
        else:
            path = self._channel_path(kind, chunk_id, obj_id)
            unlink_with_retry(path)
            with self._lock:
                self._chunk_hashes.pop(path.name, None)
                self._evict_chunk_cache(kind=kind, obj_id=obj_id, chunk_id=chunk_id)
        return removed

    # ------------------------------------------------------------------
    # Binary masks
    # ------------------------------------------------------------------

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
        # packbits+zlib encode strictly outside locks; locked guard checked under lock.
        nonzero = bool(np.any(mask_u8 > 127))
        compressed = pack_binary_mask(mask_u8)
        with self._write_lock:
            with self._lock:
                if (
                    not force
                    and key_flag == "ai"
                    and self._states.get((obj_id, frame_idx)) == "locked"
                ):
                    return False
            cid = self._chunk_id(frame_idx)
            frames = self._read_channel_chunk("mask", cid, obj_id, copy_dict=True)
            frames[frame_idx] = (key_flag, compressed)
            self._write_channel_chunk("mask", cid, frames, save_index=False, obj_id=obj_id)
            with self._lock:
                self._states[(obj_id, frame_idx)] = key_flag
                if nonzero:
                    self._nonzero_masks.add((obj_id, frame_idx))
                else:
                    self._nonzero_masks.discard((obj_id, frame_idx))
            self._save_index()
            return True

    def get_mask(self, frame_idx: int, *, obj_id: int = 1) -> NDArray[np.uint8] | None:
        """Load binary mask ``(H, W)`` uint8 ``(0/255)`` for ``frame_idx``, or ``None``."""
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            return None
        cid = self._chunk_id(frame_idx)
        frames = self._read_channel_chunk("mask", cid, obj_id)
        entry = frames.get(frame_idx)
        if entry is None:
            return None
        _kflag, compressed = entry
        return unpack_binary_mask(compressed, self.width, self.height)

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

    def has_any_mask(self, start_frame: int, end_frame: int, *, obj_id: int = 1) -> bool:
        """Return ``True`` if any non-empty binary mask exists in ``[start_frame, end_frame]``."""
        _validate_obj_id(obj_id)
        lo = max(0, start_frame)
        if end_frame < lo:
            return False
        with self._lock:
            if self._nonzero_known:
                if (end_frame - lo + 1) <= len(self._nonzero_masks):
                    return any(
                        (obj_id, fidx) in self._nonzero_masks for fidx in range(lo, end_frame + 1)
                    )
                return any(
                    oid == obj_id and lo <= fidx <= end_frame for oid, fidx in self._nonzero_masks
                )
        for _fidx, mask_u8 in self.iter_masks_in_range(lo, end_frame, obj_id=obj_id):
            if bool(np.any(mask_u8)):
                return True
        return False

    def list_nonzero_mask_frames(
        self, start_frame: int, end_frame: int, *, obj_id: int = 1
    ) -> list[int]:
        """Sorted frame indices with non-empty binary masks in ``[start_frame, end_frame]``."""
        _validate_obj_id(obj_id)
        lo = max(0, start_frame)
        if end_frame < lo:
            return []
        with self._lock:
            if self._nonzero_known:
                if (end_frame - lo + 1) <= len(self._nonzero_masks):
                    return [
                        fidx
                        for fidx in range(lo, end_frame + 1)
                        if (obj_id, fidx) in self._nonzero_masks
                    ]
                return sorted(
                    fidx
                    for oid, fidx in self._nonzero_masks
                    if oid == obj_id and lo <= fidx <= end_frame
                )
        return [
            fidx
            for fidx, mask_u8 in self.iter_masks_in_range(lo, end_frame, obj_id=obj_id)
            if bool(np.any(mask_u8))
        ]

    def iter_masks_in_range(
        self, start_frame: int, end_frame: int, *, obj_id: int = 1
    ) -> Iterator[tuple[int, NDArray[np.uint8]]]:
        """Stream ``(frame_idx, mask_u8)`` in ``[start_frame, end_frame]`` one chunk at a time."""
        _validate_obj_id(obj_id)
        lo = max(0, start_frame)
        if end_frame < lo:
            return
        with self._lock:
            by_chunk: dict[int, list[int]] = {}
            if (end_frame - lo + 1) <= len(self._states):
                for fidx in range(lo, end_frame + 1):
                    if (obj_id, fidx) in self._states:
                        by_chunk.setdefault(self._chunk_id(fidx), []).append(fidx)
            else:
                matched = sorted(
                    fidx for oid, fidx in self._states if oid == obj_id and lo <= fidx <= end_frame
                )
                for fidx in matched:
                    by_chunk.setdefault(self._chunk_id(fidx), []).append(fidx)
        for cid in sorted(by_chunk):
            blobs: list[tuple[int, bytes]] = []
            frames = self._read_channel_chunk("mask", cid, obj_id)
            for fidx in by_chunk[cid]:
                entry = frames.get(fidx)
                if entry is not None:
                    blobs.append((fidx, entry[1]))
            for fidx, compressed in blobs:
                yield fidx, unpack_binary_mask(compressed, self.width, self.height)

    def get_masks_in_range(
        self, start_frame: int, end_frame: int, *, obj_id: int = 1
    ) -> dict[int, NDArray[np.uint8]]:
        """Load all stored binary masks in ``[start_frame, end_frame]``, reading each chunk once."""
        return dict(self.iter_masks_in_range(start_frame, end_frame, obj_id=obj_id))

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
        encoded_items: list[tuple[int, bytes, KeyFlag, bool]] = []
        for fidx, (mask_u8, kflag) in items.items():
            if fidx < 0:
                raise BadInputError(f"frame_idx must be >= 0, got {fidx}")
            if mask_u8.shape != (self.height, self.width):
                raise BadInputError(
                    f"Mask shape mismatch: expected {(self.height, self.width)}, "
                    f"got {mask_u8.shape}"
                )
            encoded_items.append(
                (fidx, pack_binary_mask(mask_u8), kflag, bool(np.any(mask_u8 > 127)))
            )
        with self._write_lock:
            by_chunk: dict[int, list[tuple[int, bytes, KeyFlag, bool]]] = {}
            with self._lock:
                for fidx, compressed, kflag, nonzero in encoded_items:
                    if not force and kflag == "ai" and self._states.get((obj_id, fidx)) == "locked":
                        continue
                    by_chunk.setdefault(self._chunk_id(fidx), []).append(
                        (fidx, compressed, kflag, nonzero)
                    )
            if not by_chunk:
                return 0

            written = 0
            alpha_to_delete: dict[int, list[int]] = {}
            for cid, entries in by_chunk.items():
                frames = self._read_channel_chunk("mask", cid, obj_id, copy_dict=True)
                for fidx, compressed, kflag, _nonzero in entries:
                    frames[fidx] = (kflag, compressed)
                self._write_channel_chunk("mask", cid, frames, save_index=False, obj_id=obj_id)
                with self._lock:
                    for fidx, _compressed, kflag, nonzero in entries:
                        self._states[(obj_id, fidx)] = kflag
                        if nonzero:
                            self._nonzero_masks.add((obj_id, fidx))
                        else:
                            self._nonzero_masks.discard((obj_id, fidx))
                        written += 1
                        if delete_alpha and (
                            (obj_id, fidx) in self._alpha_frames
                            or (obj_id, fidx) in self._crop_alpha_frames
                        ):
                            alpha_to_delete.setdefault(cid, []).append(fidx)

            for cid, f_list in alpha_to_delete.items():
                self._delete_frames_from_channel("alpha", cid, f_list, obj_id=obj_id)
                self._delete_frames_from_channel("crop", cid, f_list, obj_id=obj_id)

            self._save_index()
            return written

    # ------------------------------------------------------------------
    # Soft alpha (proxy-resolution & native crop-resolution)
    # ------------------------------------------------------------------

    def put_alpha(self, frame_idx: int, alpha_u8: NDArray[np.uint8], *, obj_id: int = 1) -> None:
        """Store lossless 8-bit soft alpha ``(H, W)`` for ``frame_idx`` (docs/04 §4)."""
        _validate_obj_id(obj_id)
        self.put_alphas_batch({frame_idx: alpha_u8}, obj_id=obj_id)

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
            raw_bytes = np.ascontiguousarray(alpha_u8, dtype=np.uint8).tobytes()
            encoded_by_chunk.setdefault(self._chunk_id(fidx), []).append((fidx, raw_bytes))
        with self._write_lock:
            written = 0
            for cid, entries in encoded_by_chunk.items():
                frames = self._read_channel_chunk("alpha", cid, obj_id, copy_dict=True)
                for fidx, blob in entries:
                    frames[fidx] = ("ai", blob)
                self._write_channel_chunk("alpha", cid, frames, save_index=False, obj_id=obj_id)
                with self._lock:
                    for fidx, _blob in entries:
                        self._alpha_frames.add((obj_id, fidx))
                        written += 1
            self._save_index()
            return written

    def get_alpha(self, frame_idx: int, *, obj_id: int = 1) -> NDArray[np.uint8] | None:
        """Load lossless 8-bit soft alpha ``(H, W)`` uint8 for ``frame_idx``, or ``None``.

        Prefers explicit proxy-resolution alpha when present, otherwise synthesizes
        proxy alpha on the fly from native crop-resolution alpha.
        """
        _validate_obj_id(obj_id)
        if frame_idx < 0:
            return None
        with self._lock:
            has_explicit = (obj_id, frame_idx) in self._alpha_frames
            has_crop = (obj_id, frame_idx) in self._crop_alpha_frames
        if has_explicit:
            cid = self._chunk_id(frame_idx)
            frames = self._read_channel_chunk("alpha", cid, obj_id)
            entry = frames.get(frame_idx)
            if entry is not None:
                raw_blob = entry[1]
                if len(raw_blob) != self.width * self.height:
                    return None
                return (
                    np.frombuffer(raw_blob, dtype=np.uint8)
                    .reshape((self.height, self.width))
                    .copy()
                )
        if has_crop:
            crop = self.get_crop_alpha(frame_idx, obj_id=obj_id)
            if crop is not None:
                return _synthesize_proxy_alpha_from_crop(crop, self.width, self.height)
        return None

    def has_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        _validate_obj_id(obj_id)
        with self._lock:
            return (obj_id, frame_idx) in self._alpha_frames or (
                obj_id,
                frame_idx,
            ) in self._crop_alpha_frames

    def list_alpha_frames(self, *, obj_id: int = 1) -> list[int]:
        """Return sorted frame indices that have proxy or crop alpha stored for ``obj_id``."""
        _validate_obj_id(obj_id)
        with self._lock:
            frames = {f for oid, f in self._alpha_frames if oid == obj_id}
            frames.update(f for oid, f in self._crop_alpha_frames if oid == obj_id)
            return sorted(frames)

    @staticmethod
    def _encode_crop_alpha_raw(entry: CropAlphaEntry) -> bytes:
        arr = np.ascontiguousarray(entry.alpha_u8, dtype=np.uint8)
        if arr.ndim != 2:
            raise BadInputError(f"Crop alpha must be 2D, got {arr.shape}")
        ch, cw = int(arr.shape[0]), int(arr.shape[1])
        x0, y0, x1, y1 = entry.crop_box
        hdr = _CROP_ALPHA_HDR.pack(x0, y0, x1, y1, entry.full_w, entry.full_h, cw, ch)
        return hdr + arr.tobytes()

    @staticmethod
    def _decode_crop_alpha_raw(blob: bytes) -> CropAlphaEntry | None:
        hdr_sz = _CROP_ALPHA_HDR.size
        if len(blob) < hdr_sz:
            return None
        x0, y0, x1, y1, full_w, full_h, cw, ch = _CROP_ALPHA_HDR.unpack_from(blob, 0)
        nbytes = cw * ch
        if len(blob) - hdr_sz != nbytes:
            return None
        arr = (
            np.frombuffer(blob, dtype=np.uint8, count=nbytes, offset=hdr_sz)
            .reshape((ch, cw))
            .copy()
        )
        return CropAlphaEntry(
            alpha_u8=arr,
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
                (fidx, self._encode_crop_alpha_raw(entry))
            )
        with self._write_lock:
            written = 0
            for cid, entries in encoded_by_chunk.items():
                frames = self._read_channel_chunk("crop", cid, obj_id, copy_dict=True)
                for fidx, blob in entries:
                    frames[fidx] = ("ai", blob)
                self._write_channel_chunk("crop", cid, frames, save_index=False, obj_id=obj_id)
                with self._lock:
                    for fidx, _blob in entries:
                        self._crop_alpha_frames.add((obj_id, fidx))
                        written += 1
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
        frames = self._read_channel_chunk("crop", cid, obj_id)
        entry = frames.get(frame_idx)
        if entry is None:
            return None
        _kflag, blob = entry
        return self._decode_crop_alpha_raw(blob)

    def has_crop_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        _validate_obj_id(obj_id)
        with self._lock:
            return (obj_id, frame_idx) in self._crop_alpha_frames

    # ------------------------------------------------------------------
    # Deletion, clearing & queries
    # ------------------------------------------------------------------

    def delete_crop_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        """Invalidate stored crop-resolution alpha for ``frame_idx``."""
        _validate_obj_id(obj_id)
        with self._write_lock:
            with self._lock:
                if (obj_id, frame_idx) not in self._crop_alpha_frames:
                    return False
            cid = self._chunk_id(frame_idx)
            self._delete_frames_from_channel("crop", cid, [frame_idx], obj_id=obj_id)
            self._save_index()
            return True

    def delete_alpha(self, frame_idx: int, *, obj_id: int = 1) -> bool:
        """Invalidate stored soft alpha (proxy + crop) for ``frame_idx`` in one index write."""
        _validate_obj_id(obj_id)
        with self._write_lock:
            cid = self._chunk_id(frame_idx)
            removed_crop = self._delete_frames_from_channel("crop", cid, [frame_idx], obj_id=obj_id)
            removed_alpha = self._delete_frames_from_channel(
                "alpha", cid, [frame_idx], obj_id=obj_id
            )
            if removed_crop or removed_alpha:
                self._save_index()
                return True
            return False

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

        with self._write_lock:
            removed_frames: set[int] = set()
            for cid, f_list in by_chunk.items():
                for kind in ("mask", "alpha", "crop"):
                    removed_frames.update(
                        self._delete_frames_from_channel(kind, cid, f_list, obj_id=obj_id)
                    )
            if removed_frames:
                self._save_index()
            return len(removed_frames)

    def _chunk_files_for(self, obj_id: int | None, *, kinds: tuple[ChannelKind, ...]) -> list[Path]:
        prefixes = tuple(f"{_CHANNELS[k].prefix}_" for k in kinds)
        files: list[Path] = []
        for p in self.masks_dir.glob("*.vmk"):
            if not any(p.name.startswith(prefix) for prefix in prefixes):
                continue
            if obj_id is not None and self._obj_id_from_chunk_name(p.name) != obj_id:
                continue
            files.append(p)
        return files

    def _clear_channels(self, kinds: tuple[ChannelKind, ...], *, obj_id: int | None = None) -> None:
        if obj_id is not None:
            _validate_obj_id(obj_id)
        with self._write_lock:
            files = self._chunk_files_for(obj_id, kinds=kinds)
            for p in files:
                unlink_with_retry(p)
            with self._lock:
                self._revision += 1
                for p in files:
                    self._chunk_hashes.pop(p.name, None)
                all_three = len(kinds) == 3
                if obj_id is None:
                    if all_three:
                        self._chunk_hashes.clear()
                        self._clear_all_caches_locked()
                    if "mask" in kinds:
                        self._states.clear()
                        self._nonzero_masks.clear()
                        self._nonzero_known = True
                    if "alpha" in kinds:
                        self._alpha_frames.clear()
                    if "crop" in kinds:
                        self._crop_alpha_frames.clear()
                    if not all_three:
                        for kind in kinds:
                            self._evict_chunk_cache(kind=kind)
                else:
                    if "mask" in kinds:
                        self._states = {k: v for k, v in self._states.items() if k[0] != obj_id}
                        self._nonzero_masks = {
                            ref for ref in self._nonzero_masks if ref[0] != obj_id
                        }
                    if "alpha" in kinds:
                        self._alpha_frames = {ref for ref in self._alpha_frames if ref[0] != obj_id}
                    if "crop" in kinds:
                        self._crop_alpha_frames = {
                            ref for ref in self._crop_alpha_frames if ref[0] != obj_id
                        }
                    for kind in kinds:
                        self._evict_chunk_cache(kind=kind, obj_id=obj_id)
            self._save_index()

    def clear_alpha(self, *, obj_id: int | None = None) -> None:
        """Clear soft+crop alpha chunks (one object, or all when ``obj_id=None``)."""
        self._clear_channels(("alpha", "crop"), obj_id=obj_id)

    def clear(self, *, obj_id: int | None = None) -> None:
        """Clear all chunks (one object, or all when ``obj_id=None``; legacy default)."""
        self._clear_channels(("mask", "alpha", "crop"), obj_id=obj_id)

    def delete_object(self, obj_id: int) -> int:
        """Delete every chunk/state for ``obj_id``; returns distinct frames removed."""
        _validate_obj_id(obj_id)
        with self._write_lock:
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
        with self._write_lock:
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
                paths = [p for p in self.masks_dir.iterdir() if p.is_file()]
            else:
                paths = self._chunk_files_for(obj_id, kinds=("mask", "alpha", "crop"))
        total = 0
        for p in paths:
            try:
                total += p.stat().st_size
            except OSError:
                continue
        return total
