"""Project file (.vmt.json) save/load, media relink, and crash-safe autosave (M4-06, FR-S03).

Implements docs/04 §6:
- Versioned JSON project file (no media, no AI masks)
- Head+tail 4 MB SHA-256 media identity for relinking moved clips (T-U05)
- Base64(zlib(packbits)) encoding for locked keyframes at proxy resolution
- Atomic writes (.partial -> fsync -> os.replace) and size warning > 50 MB
- Crash-safe autosave under ``<data_root>/autosave/latest.vmt.json``
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vmt.core.atomic import atomic_write_json
from vmt.core.errors import BadInputError

logger = logging.getLogger(__name__)

PROJECT_VERSION = 1
PROJECT_EXT = ".vmt.json"
PROJECT_SIZE_WARN_BYTES = 50 * 1024 * 1024
AUTOSAVE_DIR_NAME = "autosave"
AUTOSAVE_FILENAME = "latest.vmt.json"
_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def compute_head_tail_hash(path: Path) -> str:
    """Compute SHA-256 of the first 4 MB and last 4 MB of ``path`` (docs/04 §6)."""
    if not path.is_file():
        raise BadInputError(f"Media file does not exist: '{path}'")
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        head = fh.read(_HASH_CHUNK_BYTES)
        digest.update(head)
        if size > _HASH_CHUNK_BYTES:
            tail_offset = max(_HASH_CHUNK_BYTES, size - _HASH_CHUNK_BYTES)
            fh.seek(tail_offset)
            digest.update(fh.read(_HASH_CHUNK_BYTES))
    return digest.hexdigest().upper()


def encode_mask_b64(mask_u8: NDArray[np.uint8]) -> str:
    """Encode binary ``(H, W)`` mask using ``packbits -> zlib -> base64``."""
    packed = np.packbits((mask_u8 > 127).astype(np.uint8).ravel()).tobytes()
    compressed = zlib.compress(packed, level=6)
    return base64.b64encode(compressed).decode("ascii")


def decode_mask_b64(encoded: str, *, width: int, height: int) -> NDArray[np.uint8]:
    """Decode ``base64(zlib(packbits))`` mask back to ``(H, W)`` uint8 ``(0/255)``."""
    if width <= 0 or height <= 0:
        raise BadInputError(f"Invalid mask dimensions {width}x{height}")
    try:
        compressed = base64.b64decode(encoded.encode("ascii"), validate=True)
        packed = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8)
    except Exception as exc:
        raise BadInputError(f"Corrupt locked key mask payload: {exc}") from exc
    n_px = width * height
    bits = np.unpackbits(packed)[:n_px]
    if bits.size != n_px:
        raise BadInputError("Locked key mask length mismatch")
    return np.ascontiguousarray(bits.reshape((height, width)) * np.uint8(255), dtype=np.uint8)


@dataclass(frozen=True)
class ProjectMediaRef:
    """Source media identity stored inside ``.vmt.json`` for relinking."""

    path: str
    size: int
    mtime: float
    hash_head_tail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size": self.size,
            "mtime": self.mtime,
            "hash_head_tail": self.hash_head_tail,
        }

    @classmethod
    def from_file(cls, path: Path) -> ProjectMediaRef:
        st = path.stat()
        return cls(
            path=str(path),
            size=int(st.st_size),
            mtime=float(st.st_mtime),
            hash_head_tail=compute_head_tail_hash(path),
        )


@dataclass(frozen=True)
class ProjectPrompt:
    """Prompts for a single frame."""

    frame: int
    points: tuple[tuple[float, float, int], ...] = ()
    box: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "points": [[x, y, lbl] for x, y, lbl in self.points],
            "box": list(self.box) if self.box is not None else None,
        }


@dataclass(frozen=True)
class ProjectLockedKey:
    """Locked user-edited or prompted frame stored at proxy resolution."""

    frame: int
    width: int
    height: int
    mask_rle_zlib_base64: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "width": self.width,
            "height": self.height,
            "mask_rle_zlib_base64": self.mask_rle_zlib_base64,
        }


@dataclass(frozen=True)
class ProjectSettings:
    """Clip-level processing and range settings."""

    quality: str = "final"
    preset: str = "prores422hq_gray"
    matting_budget_mp: float = 0.42
    refine_edges: bool = False
    in_frame: int | None = None
    out_frame: int | None = None
    edge_feather_px: float = 0.0
    edge_choke_px: float = 0.0
    matte_gamma: float = 1.0
    defringe_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality": self.quality,
            "preset": self.preset,
            "matting_budget_mp": self.matting_budget_mp,
            "refine_edges": self.refine_edges,
            "in_frame": self.in_frame,
            "out_frame": self.out_frame,
            "edge_feather_px": self.edge_feather_px,
            "edge_choke_px": self.edge_choke_px,
            "matte_gamma": self.matte_gamma,
            "defringe_enabled": self.defringe_enabled,
        }


@dataclass(frozen=True)
class VmtProject:
    """In-memory representation of a ``.vmt.json`` project file (docs/04 §6)."""

    version: int
    media: ProjectMediaRef
    prompts: tuple[ProjectPrompt, ...] = field(default_factory=tuple)
    locked_keys: tuple[ProjectLockedKey, ...] = field(default_factory=tuple)
    settings: ProjectSettings = field(default_factory=ProjectSettings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "media": self.media.to_dict(),
            "prompts": [p.to_dict() for p in self.prompts],
            "locked_keys": [k.to_dict() for k in self.locked_keys],
            "settings": self.settings.to_dict(),
        }


def save_project(path: Path, project: VmtProject) -> int:
    """Atomically write ``project`` to ``path`` and return file size in bytes."""
    atomic_write_json(path, project.to_dict())
    size_bytes = path.stat().st_size
    if size_bytes > PROJECT_SIZE_WARN_BYTES:
        logger.warning(
            "Project file '%s' is %.1f MB (> 50 MB threshold)",
            path.name,
            size_bytes / (1024 * 1024),
        )
    return size_bytes


def load_project(path: Path) -> VmtProject:
    """Load and validate a ``.vmt.json`` project file."""
    if not path.is_file():
        raise BadInputError(f"Project file does not exist: '{path}'")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BadInputError(f"Invalid project file '{path.name}': {exc}") from exc
    if not isinstance(raw, dict):
        raise BadInputError("Project file root must be a JSON object")

    ver = raw.get("version")
    if ver != PROJECT_VERSION:
        raise BadInputError(f"Unsupported project version {ver!r} (expected {PROJECT_VERSION})")

    raw_media = raw.get("media")
    if not isinstance(raw_media, dict) or not isinstance(raw_media.get("path"), str):
        raise BadInputError("Project file missing 'media.path'")
    media = ProjectMediaRef(
        path=str(raw_media["path"]),
        size=int(raw_media.get("size", 0)),
        mtime=float(raw_media.get("mtime", 0.0)),
        hash_head_tail=str(raw_media.get("hash_head_tail", "")),
    )

    prompts: list[ProjectPrompt] = []
    for item in raw.get("prompts", []):
        if not isinstance(item, dict) or "frame" not in item:
            continue
        pts = tuple(
            (float(p[0]), float(p[1]), int(p[2]))
            for p in item.get("points", [])
            if isinstance(p, list) and len(p) == 3
        )
        raw_box = item.get("box")
        box = (
            (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
            if isinstance(raw_box, list) and len(raw_box) == 4
            else None
        )
        prompts.append(ProjectPrompt(frame=int(item["frame"]), points=pts, box=box))

    locked_keys: list[ProjectLockedKey] = []
    for item in raw.get("locked_keys", []):
        if not isinstance(item, dict):
            continue
        b64 = item.get("mask_rle_zlib_base64")
        if not isinstance(b64, str) or "frame" not in item:
            continue
        locked_keys.append(
            ProjectLockedKey(
                frame=int(item["frame"]),
                width=int(item.get("width", 0)),
                height=int(item.get("height", 0)),
                mask_rle_zlib_base64=b64,
            )
        )

    raw_set = raw.get("settings")
    s_dict = raw_set if isinstance(raw_set, dict) else {}
    settings = ProjectSettings(
        quality=str(s_dict.get("quality", "final")),
        preset=str(s_dict.get("preset", "prores422hq_gray")),
        matting_budget_mp=float(s_dict.get("matting_budget_mp", 0.42)),
        refine_edges=bool(s_dict.get("refine_edges", False)),
        in_frame=int(s_dict["in_frame"]) if s_dict.get("in_frame") is not None else None,
        out_frame=int(s_dict["out_frame"]) if s_dict.get("out_frame") is not None else None,
        edge_feather_px=float(s_dict.get("edge_feather_px", 0.0)),
        edge_choke_px=float(s_dict.get("edge_choke_px", 0.0)),
        matte_gamma=float(s_dict.get("matte_gamma", 1.0)),
        defringe_enabled=bool(s_dict.get("defringe_enabled", False)),
    )

    return VmtProject(
        version=PROJECT_VERSION,
        media=media,
        prompts=tuple(prompts),
        locked_keys=tuple(locked_keys),
        settings=settings,
    )


def relink_project_media(project: VmtProject, candidate_path: Path) -> bool:
    """Verify whether ``candidate_path`` matches ``project.media`` by head+tail hash."""
    if not candidate_path.is_file():
        return False
    if project.media.size > 0 and candidate_path.stat().st_size != project.media.size:
        return False
    if project.media.hash_head_tail:
        return compute_head_tail_hash(candidate_path) == project.media.hash_head_tail
    return True


def autosave_path(data_root: Path) -> Path:
    return data_root / AUTOSAVE_DIR_NAME / AUTOSAVE_FILENAME


def clear_autosave(data_root: Path) -> None:
    p = autosave_path(data_root)
    p.unlink(missing_ok=True)


def find_autosave(data_root: Path) -> Path | None:
    p = autosave_path(data_root)
    return p if p.is_file() else None
