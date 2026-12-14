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
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vmt.core.atomic import atomic_write_json
from vmt.core.errors import BadInputError
from vmt.core.identity import (
    LEGACY_PROJECT_FILE_EXTENSION,
    PROJECT_FILE_EXTENSION,
    PROJECT_FILE_EXTENSIONS,
)

logger = logging.getLogger(__name__)

PROJECT_VERSION = 2
PROJECT_VERSION_LEGACY = 1
PROJECT_EXT = PROJECT_FILE_EXTENSION
PROJECT_SIZE_WARN_BYTES = 50 * 1024 * 1024
AUTOSAVE_DIR_NAME = "autosave"
AUTOSAVE_FILENAME = f"latest{PROJECT_FILE_EXTENSION}"
_LEGACY_AUTOSAVE_FILENAME = f"latest{LEGACY_PROJECT_FILE_EXTENSION}"
_HASH_CHUNK_BYTES = 4 * 1024 * 1024


def is_project_file(path: Path) -> bool:
    """Return True if ``path`` has a supported project extension (current or legacy)."""
    lower = path.name.lower()
    return any(lower.endswith(ext) for ext in PROJECT_FILE_EXTENSIONS)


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


# Curated high-contrast palette for subject layers (v0.4 Stage 3A). Index cycles
# as (obj_id - 1) % len(DEFAULT_LAYER_COLORS); first color keeps the legacy red tint.
DEFAULT_LAYER_COLORS: tuple[tuple[int, int, int], ...] = (
    (235, 55, 55),
    (55, 160, 255),
    (80, 220, 120),
    (255, 180, 40),
    (190, 110, 255),
    (40, 220, 210),
    (255, 110, 180),
    (240, 240, 240),
)


def default_layer_color(obj_id: int) -> tuple[int, int, int]:
    """Return the curated default ``color_rgb`` for ``obj_id`` (>= 1)."""
    if obj_id < 1:
        raise BadInputError(f"obj_id must be >= 1, got {obj_id}")
    return DEFAULT_LAYER_COLORS[(obj_id - 1) % len(DEFAULT_LAYER_COLORS)]


@dataclass(frozen=True)
class SubjectLayer:
    """One tracked subject/layer in a multi-subject project (v0.4 Stage 3A, P-17 aside).

    ``obj_id`` is >= 1 and stable for the life of the project; ``color_rgb`` is a
    display tint only and carries no mask data.
    """

    obj_id: int
    name: str
    color_rgb: tuple[int, int, int]
    visible: bool = True
    locked: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.obj_id, int) or isinstance(self.obj_id, bool) or self.obj_id < 1:
            raise BadInputError(f"SubjectLayer obj_id must be >= 1, got {self.obj_id!r}")
        if not isinstance(self.name, str) or not self.name:
            raise BadInputError("SubjectLayer name must be a non-empty string")
        try:
            color = tuple(int(c) for c in self.color_rgb)
        except (TypeError, ValueError) as exc:
            raise BadInputError(
                f"SubjectLayer color_rgb must be 3 ints, got {self.color_rgb!r}"
            ) from exc
        if len(color) != 3 or any(c < 0 or c > 255 for c in color):
            raise BadInputError(f"SubjectLayer color_rgb values must be in [0, 255], got {color!r}")
        object.__setattr__(self, "color_rgb", color)

    def to_dict(self) -> dict[str, Any]:
        return {
            "obj_id": self.obj_id,
            "name": self.name,
            "color_rgb": list(self.color_rgb),
            "visible": self.visible,
            "locked": self.locked,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SubjectLayer:
        """Build from a ``layers[]`` entry; missing fields fall back to per-obj defaults."""
        obj_id = int(raw.get("obj_id", 1))
        name = raw.get("name")
        raw_color = raw.get("color_rgb")
        color = (
            (int(raw_color[0]), int(raw_color[1]), int(raw_color[2]))
            if isinstance(raw_color, (list, tuple)) and len(raw_color) == 3
            else default_layer_color(obj_id)
        )
        return cls(
            obj_id=obj_id,
            name=str(name) if isinstance(name, str) and name else f"Subject {obj_id}",
            color_rgb=color,
            visible=bool(raw.get("visible", True)),
            locked=bool(raw.get("locked", False)),
        )


def default_subject_layer(obj_id: int) -> SubjectLayer:
    """Return the default ``SubjectLayer`` for ``obj_id`` (``"Subject <n>"``)."""
    return SubjectLayer(
        obj_id=obj_id, name=f"Subject {obj_id}", color_rgb=default_layer_color(obj_id)
    )


def resolve_active_obj_id(layers: Iterable[SubjectLayer], requested: int | None) -> int:
    """Active obj_id: ``requested`` when it names a layer, else first layer (else 1)."""
    layer_ids = [layer.obj_id for layer in layers]
    if isinstance(requested, int) and not isinstance(requested, bool) and requested in layer_ids:
        return requested
    return layer_ids[0] if layer_ids else 1


def visible_layer_obj_ids(
    layers: Iterable[SubjectLayer], target_obj_ids: Iterable[int] = ()
) -> tuple[int, ...]:
    """Visible layer obj_ids in layer order, optionally restricted to ``target_obj_ids``."""
    targets = {oid for oid in target_obj_ids if isinstance(oid, int) and oid >= 1}
    return tuple(
        layer.obj_id
        for layer in layers
        if layer.visible and (not targets or layer.obj_id in targets)
    )


def locked_layer_obj_ids(layers: Iterable[SubjectLayer]) -> frozenset[int]:
    """Obj_ids whose layer is locked (never overwritten by tracking/matting)."""
    return frozenset(layer.obj_id for layer in layers if layer.locked)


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
    obj_id: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "points": [[x, y, lbl] for x, y, lbl in self.points],
            "box": list(self.box) if self.box is not None else None,
            "obj_id": self.obj_id,
        }


@dataclass(frozen=True)
class ProjectLockedKey:
    """Locked user-edited or prompted frame stored at proxy resolution."""

    frame: int
    width: int
    height: int
    mask_rle_zlib_base64: str
    obj_id: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "width": self.width,
            "height": self.height,
            "mask_rle_zlib_base64": self.mask_rle_zlib_base64,
            "obj_id": self.obj_id,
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
    layers: tuple[SubjectLayer, ...] = field(default_factory=tuple)
    active_obj_id: int = 1

    @property
    def effective_layers(self) -> tuple[SubjectLayer, ...]:
        """``layers`` if set, else the single legacy default layer (obj 1)."""
        return self.layers if self.layers else (default_subject_layer(1),)

    def to_dict(self) -> dict[str, Any]:
        # Always serialize schema v2: projects constructed against v1 (empty
        # layers, version=1) migrate on save to one default layer (Stage 3A).
        layers = self.effective_layers
        active = (
            self.active_obj_id
            if any(layer.obj_id == self.active_obj_id for layer in layers)
            else layers[0].obj_id
        )
        return {
            "version": PROJECT_VERSION,
            "media": self.media.to_dict(),
            "prompts": [p.to_dict() for p in self.prompts],
            "locked_keys": [k.to_dict() for k in self.locked_keys],
            "settings": self.settings.to_dict(),
            "layers": [layer.to_dict() for layer in layers],
            "active_obj_id": active,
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


def _parse_obj_id(raw: Any) -> int:
    """Lenient obj_id parse for project entries: invalid/missing -> 1."""
    try:
        obj_id = int(raw)
    except (TypeError, ValueError):
        return 1
    if isinstance(raw, bool) or obj_id < 1:
        return 1
    return obj_id


def _parse_layers(raw: dict[str, Any], ver: Any) -> tuple[tuple[SubjectLayer, ...], int]:
    """Parse v2 ``layers``/``active_obj_id``; v1 (or malformed v2) -> single default layer."""
    if ver != PROJECT_VERSION:
        return (default_subject_layer(1),), 1
    layers: list[SubjectLayer] = []
    seen: set[int] = set()
    raw_layers = raw.get("layers")
    if isinstance(raw_layers, list):
        for item in raw_layers:
            if not isinstance(item, dict):
                continue
            try:
                layer = SubjectLayer.from_dict(item)
            except (BadInputError, TypeError, ValueError):
                continue
            if layer.obj_id in seen:
                continue
            seen.add(layer.obj_id)
            layers.append(layer)
    if not layers:
        return (default_subject_layer(1),), 1
    active = _parse_obj_id(raw.get("active_obj_id", layers[0].obj_id))
    if active not in seen:
        active = layers[0].obj_id
    return tuple(layers), active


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
    if ver not in (PROJECT_VERSION_LEGACY, PROJECT_VERSION):
        raise BadInputError(
            f"Unsupported project version {ver!r} "
            f"(expected {PROJECT_VERSION_LEGACY} or {PROJECT_VERSION})"
        )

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
        prompts.append(
            ProjectPrompt(
                frame=int(item["frame"]),
                points=pts,
                box=box,
                obj_id=_parse_obj_id(item.get("obj_id", 1)),
            )
        )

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
                obj_id=_parse_obj_id(item.get("obj_id", 1)),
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

    layers, active_obj_id = _parse_layers(raw, ver)
    return VmtProject(
        version=PROJECT_VERSION,
        media=media,
        prompts=tuple(prompts),
        locked_keys=tuple(locked_keys),
        settings=settings,
        layers=layers,
        active_obj_id=active_obj_id,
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
    autosave_path(data_root).unlink(missing_ok=True)
    (data_root / AUTOSAVE_DIR_NAME / _LEGACY_AUTOSAVE_FILENAME).unlink(missing_ok=True)


def find_autosave(data_root: Path) -> Path | None:
    p = autosave_path(data_root)
    if p.is_file():
        return p
    legacy = data_root / AUTOSAVE_DIR_NAME / _LEGACY_AUTOSAVE_FILENAME
    return legacy if legacy.is_file() else None
