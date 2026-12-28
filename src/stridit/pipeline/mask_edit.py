"""Core mask editing engine: brush/eraser rasterization, stroke sampling, and Undo/Redo.

Satisfies M4-01, M4-03, M4-04, FR-C02, FR-C03, FR-C04, NFR-M2, and T-U03.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from stridit.core.errors import BadInputError

DEFAULT_UNDO_MAX_STEPS = 100
DEFAULT_UNDO_MAX_BYTES = 64 * 1024 * 1024  # 64 MB cap (M4-04, NFR-M2)

DirtyRoi = tuple[int, int, int, int]  # (x0, y0, x1, y1) exclusive end
EditTarget = Literal["mask", "alpha"]


def make_brush_stamp(radius: float, hardness: float = 0.8) -> NDArray[np.float32]:
    """Build a radial ``[0.0, 1.0]`` brush stamp with smooth cosine feather falloff."""
    r = max(0.5, float(radius))
    hard = max(0.0, min(1.0, float(hardness)))
    half = int(math.ceil(r))
    size = 2 * half + 1
    yy, xx = np.ogrid[-half : half + 1, -half : half + 1]
    dist = np.sqrt((xx * xx + yy * yy).astype(np.float32))

    stamp = np.zeros((size, size), dtype=np.float32)
    inner = hard * r
    if inner >= r - 1e-4:
        stamp[dist <= r] = 1.0
        return stamp

    stamp[dist <= inner] = 1.0
    ring = (dist > inner) & (dist <= r)
    t = (dist[ring] - inner) / max(1e-4, r - inner)
    stamp[ring] = 0.5 * (1.0 + np.cos(np.pi * t))
    return stamp


def _union_roi(a: DirtyRoi | None, b: DirtyRoi | None) -> DirtyRoi | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def apply_brush_segment(
    mask_u8: NDArray[np.uint8],
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    radius: float,
    hardness: float = 0.8,
    erase: bool = False,
    stamp: NDArray[np.float32] | None = None,
) -> DirtyRoi | None:
    """Rasterize a continuous capsule segment ``p0 -> p1`` into ``mask_u8`` in-place.

    Supports both binary ``0/255`` masks and soft ``0–255`` alpha mattes cleanly.
    Returns the clamped dirty ROI ``(x0, y0, x1, y1)``, or ``None`` if outside frame.
    """
    if mask_u8.ndim != 2:
        raise BadInputError(f"Expected 2D mask, got shape {mask_u8.shape}")
    h, w = mask_u8.shape
    if h <= 0 or w <= 0:
        return None

    r = max(0.5, float(radius))
    kernel = stamp if stamp is not None else make_brush_stamp(r, hardness)
    half = kernel.shape[0] // 2

    x0_f, y0_f = float(p0[0]), float(p0[1])
    x1_f, y1_f = float(p1[0]), float(p1[1])
    dist = math.hypot(x1_f - x0_f, y1_f - y0_f)
    step = max(1.0, r * 0.25)
    n_steps = max(1, int(math.ceil(dist / step)))

    if erase:
        stamp_u8 = np.rint((1.0 - kernel) * 255.0).clip(0.0, 255.0).astype(np.uint8)
    else:
        stamp_u8 = np.rint(kernel * 255.0).clip(0.0, 255.0).astype(np.uint8)

    dirty: DirtyRoi | None = None
    for idx in range(n_steps + 1):
        t = idx / float(n_steps) if n_steps > 0 else 0.0
        cx = int(round(x0_f + (x1_f - x0_f) * t))
        cy = int(round(y0_f + (y1_f - y0_f) * t))

        rx0 = max(0, cx - half)
        ry0 = max(0, cy - half)
        rx1 = min(w, cx + half + 1)
        ry1 = min(h, cy + half + 1)
        if rx1 <= rx0 or ry1 <= ry0:
            continue

        kx0 = rx0 - (cx - half)
        ky0 = ry0 - (cy - half)
        kx1 = kx0 + (rx1 - rx0)
        ky1 = ky0 + (ry1 - ry0)
        s_patch = stamp_u8[ky0:ky1, kx0:kx1]
        dst = mask_u8[ry0:ry1, rx0:rx1]

        if erase:
            np.minimum(dst, s_patch, out=dst)
        else:
            np.maximum(dst, s_patch, out=dst)

        dirty = _union_roi(dirty, (rx0, ry0, rx1, ry1))

    return dirty


def apply_brush_stroke(
    mask_u8: NDArray[np.uint8],
    points: list[tuple[float, float]],
    *,
    radius: float,
    hardness: float = 0.8,
    erase: bool = False,
) -> DirtyRoi | None:
    """Rasterize a polyline of pointer samples into ``mask_u8`` in-place."""
    if not points:
        return None
    stamp = make_brush_stamp(radius, hardness)
    dirty: DirtyRoi | None = None
    if len(points) == 1:
        return apply_brush_segment(
            mask_u8,
            points[0],
            points[0],
            radius=radius,
            hardness=hardness,
            erase=erase,
            stamp=stamp,
        )
    for idx in range(len(points) - 1):
        seg_roi = apply_brush_segment(
            mask_u8,
            points[idx],
            points[idx + 1],
            radius=radius,
            hardness=hardness,
            erase=erase,
            stamp=stamp,
        )
        dirty = _union_roi(dirty, seg_roi)
    return dirty


def sample_stroke_prompt_points(
    points: list[tuple[float, float]],
    *,
    min_spacing_px: float = 28.0,
    max_points: int = 12,
) -> list[tuple[float, float]]:
    """Sample well-spaced prompt points along a dragged pointer stroke."""
    if not points:
        return []
    if len(points) == 1 or max_points <= 1:
        return [points[0]]

    spacing = max(4.0, float(min_spacing_px))
    sampled: list[tuple[float, float]] = [points[0]]
    accum = 0.0
    prev_x, prev_y = points[0]
    for pt in points[1:]:
        dx = pt[0] - prev_x
        dy = pt[1] - prev_y
        seg_len = math.hypot(dx, dy)
        accum += seg_len
        if accum >= spacing:
            sampled.append(pt)
            accum = 0.0
        prev_x, prev_y = pt

    if points[-1] != sampled[-1] and math.hypot(
        points[-1][0] - sampled[-1][0], points[-1][1] - sampled[-1][1]
    ) >= (spacing * 0.4):
        sampled.append(points[-1])

    if len(sampled) > max_points:
        indices = np.linspace(0, len(sampled) - 1, max_points, dtype=int)
        sampled = [sampled[int(i)] for i in indices]
    return sampled


@dataclass(frozen=True)
class MaskPatchEdit:
    """Compact zlib-compressed ROI delta for Undo/Redo of brush/eraser edits."""

    frame_idx: int
    target: EditTarget
    roi: DirtyRoi
    before_zlib: bytes
    after_zlib: bytes
    prev_key_flag: str | None
    new_key_flag: str | None
    prev_strip_state: str | None
    new_strip_state: str | None
    had_alpha_before: bool = False
    obj_id: int = 1

    @property
    def byte_size(self) -> int:
        return len(self.before_zlib) + len(self.after_zlib) + 128


@dataclass(frozen=True)
class PromptEdit:
    """Undo/Redo record for point/stroke/box prompt additions on a frame."""

    frame_idx: int
    before_points: tuple[tuple[float, float, int], ...]
    before_box: tuple[float, float, float, float] | None
    after_points: tuple[tuple[float, float, int], ...]
    after_box: tuple[float, float, float, float] | None
    obj_id: int = 1

    @property
    def byte_size(self) -> int:
        return (len(self.before_points) + len(self.after_points)) * 32 + 64


@dataclass(frozen=True)
class BatchMaskEdit:
    """Group of mask patch edits undone/redone as a single step (M4-05)."""

    edits: tuple[MaskPatchEdit, ...]

    @property
    def obj_id(self) -> int:
        """Owning ``obj_id`` (first edit's; batches are single-object by construction)."""
        return self.edits[0].obj_id if self.edits else 1

    @property
    def byte_size(self) -> int:
        return sum(e.byte_size for e in self.edits) + 64


EditRecord = MaskPatchEdit | PromptEdit | BatchMaskEdit


def record_obj_id(record: EditRecord) -> int:
    """Return the ``obj_id`` that owns ``record`` (default 1 for legacy entries)."""
    return record.obj_id


def make_mask_patch_edit(
    frame_idx: int,
    target: EditTarget,
    before_u8: NDArray[np.uint8],
    after_u8: NDArray[np.uint8],
    roi: DirtyRoi,
    *,
    prev_key_flag: str | None,
    prev_strip_state: str | None,
    new_key_flag: str | None = "locked",
    new_strip_state: str | None = "locked",
    had_alpha_before: bool = False,
    obj_id: int = 1,
) -> MaskPatchEdit:
    """Create a compressed ROI patch record from ``before_u8`` and ``after_u8``."""
    x0, y0, x1, y1 = roi
    b_patch = np.ascontiguousarray(before_u8[y0:y1, x0:x1], dtype=np.uint8).tobytes()
    a_patch = np.ascontiguousarray(after_u8[y0:y1, x0:x1], dtype=np.uint8).tobytes()
    return MaskPatchEdit(
        frame_idx=frame_idx,
        target=target,
        roi=roi,
        before_zlib=zlib.compress(b_patch, level=1),
        after_zlib=zlib.compress(a_patch, level=1),
        prev_key_flag=prev_key_flag,
        new_key_flag=new_key_flag,
        prev_strip_state=prev_strip_state,
        new_strip_state=new_strip_state,
        had_alpha_before=had_alpha_before,
        obj_id=obj_id,
    )


def apply_patch(
    full_u8: NDArray[np.uint8],
    roi: DirtyRoi,
    patch_zlib: bytes,
) -> NDArray[np.uint8]:
    """Apply a zlib-compressed ROI patch onto a copy of ``full_u8``."""
    x0, y0, x1, y1 = roi
    out = full_u8.copy()
    raw = zlib.decompress(patch_zlib)
    patch = np.frombuffer(raw, dtype=np.uint8).reshape((y1 - y0, x1 - x0))
    out[y0:y1, x0:x1] = patch
    return out


class MaskUndoStack:
    """Bounded Undo/Redo stack enforcing step count (>= 50) and byte budget."""

    def __init__(
        self,
        *,
        max_steps: int = DEFAULT_UNDO_MAX_STEPS,
        max_bytes: int = DEFAULT_UNDO_MAX_BYTES,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self.max_bytes = max(1024, int(max_bytes))
        self._undo: list[EditRecord] = []
        self._redo: list[EditRecord] = []

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def undo_count(self) -> int:
        return len(self._undo)

    @property
    def redo_count(self) -> int:
        return len(self._redo)

    @property
    def total_bytes(self) -> int:
        return sum(r.byte_size for r in self._undo) + sum(r.byte_size for r in self._redo)

    def push(self, record: EditRecord) -> None:
        self._undo.append(record)
        self._redo.clear()
        self._enforce_limits()

    @staticmethod
    def _validate_obj_id(obj_id: int | None) -> None:
        if obj_id is not None and obj_id < 1:
            raise BadInputError(f"obj_id must be >= 1, got {obj_id}")

    @staticmethod
    def _pop_matching(stack: list[EditRecord], obj_id: int | None) -> EditRecord | None:
        """Pop the newest record; when ``obj_id`` is given, only a record for that layer.

        Layer-scoped pop leaves other layers' entries (and their relative order)
        untouched, so undo after a layer switch can only target the edited layer.
        """
        if obj_id is None:
            return stack.pop() if stack else None
        for idx in range(len(stack) - 1, -1, -1):
            if record_obj_id(stack[idx]) == obj_id:
                return stack.pop(idx)
        return None

    def undo(self, obj_id: int | None = None) -> EditRecord | None:
        """Pop the newest undo record (newest for ``obj_id`` when given)."""
        self._validate_obj_id(obj_id)
        rec = self._pop_matching(self._undo, obj_id)
        if rec is None:
            return None
        self._redo.append(rec)
        return rec

    def redo(self, obj_id: int | None = None) -> EditRecord | None:
        """Pop the newest redo record (newest for ``obj_id`` when given)."""
        self._validate_obj_id(obj_id)
        rec = self._pop_matching(self._redo, obj_id)
        if rec is None:
            return None
        self._undo.append(rec)
        self._enforce_limits()
        return rec

    def remove_obj_id(self, obj_id: int) -> int:
        """Drop every record owned by ``obj_id`` (deleted layer); returns count removed."""
        self._validate_obj_id(obj_id)
        before = len(self._undo) + len(self._redo)
        self._undo = [rec for rec in self._undo if record_obj_id(rec) != obj_id]
        self._redo = [rec for rec in self._redo if record_obj_id(rec) != obj_id]
        return before - (len(self._undo) + len(self._redo))

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def _enforce_limits(self) -> None:
        while len(self._undo) > self.max_steps:
            self._undo.pop(0)
        while len(self._undo) > 1 and self.total_bytes > self.max_bytes:
            if self._redo:
                self._redo.pop(0)
            else:
                self._undo.pop(0)
