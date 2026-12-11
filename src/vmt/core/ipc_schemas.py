"""Typed IPC command and event payload schemas (v0.2-A, docs/04 §2).

Provides frozen dataclasses with ``to_dict()`` and ``from_dict()`` validation
across ``media``, ``tracker``, ``matting``, and ``export`` worker boundaries so
``mypy --strict`` catches schema mismatches statically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vmt.core.errors import BadInputError


def _req_str(d: dict[str, Any], key: str) -> str:
    val = d.get(key)
    if not isinstance(val, str) or not val.strip():
        raise BadInputError(f"IPC field '{key}' must be a non-empty string")
    return val


def _opt_str(d: dict[str, Any], key: str) -> str | None:
    val = d.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise BadInputError(f"IPC field '{key}' must be a string or null")
    return val


def _req_int(d: dict[str, Any], key: str) -> int:
    val = d.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise BadInputError(f"IPC field '{key}' must be an integer")
    return val


def _opt_int(d: dict[str, Any], key: str, default: int = 0) -> int:
    val = d.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise BadInputError(f"IPC field '{key}' must be an integer")
    return val


def _opt_float(d: dict[str, Any], key: str, default: float = 0.0) -> float:
    val = d.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BadInputError(f"IPC field '{key}' must be a number")
    return float(val)


def _opt_bool(d: dict[str, Any], key: str, default: bool = False) -> bool:
    val = d.get(key, default)
    if not isinstance(val, bool):
        raise BadInputError(f"IPC field '{key}' must be a boolean")
    return val


# ---------------------------------------------------------------------------
# Media worker commands
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MediaOpenCmd:
    path: str
    session_dir: str
    session_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "session_dir": self.session_dir,
            "session_id": self.session_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MediaOpenCmd:
        return cls(
            path=_req_str(d, "path"),
            session_dir=_req_str(d, "session_dir"),
            session_id=_req_str(d, "session_id"),
        )


@dataclass(frozen=True)
class MediaFullFrameCmd:
    index: int

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MediaFullFrameCmd:
        idx = _req_int(d, "index")
        if idx < 0:
            raise BadInputError(f"IPC field 'index' must be >= 0, got {idx}")
        return cls(index=idx)


@dataclass(frozen=True)
class MediaProxySegmentCmd:
    start: int
    count: int
    dir: str
    max_h: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"start": self.start, "count": self.count, "dir": self.dir}
        if self.max_h is not None:
            out["max_h"] = self.max_h
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MediaProxySegmentCmd:
        raw_max_h = d.get("max_h")
        max_h: int | None = None
        if raw_max_h is not None:
            if isinstance(raw_max_h, bool) or not isinstance(raw_max_h, int) or raw_max_h < 2:
                raise BadInputError("IPC field 'max_h' must be an integer >= 2")
            max_h = raw_max_h
        return cls(
            start=_req_int(d, "start"),
            count=_req_int(d, "count"),
            dir=_req_str(d, "dir"),
            max_h=max_h,
        )


@dataclass(frozen=True)
class MediaCropChunkCmd:
    start: int
    count: int
    box: tuple[int, int, int, int]
    out_w: int
    out_h: int
    dir: str
    file_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "count": self.count,
            "box": list(self.box),
            "out_w": self.out_w,
            "out_h": self.out_h,
            "dir": self.dir,
            "file_offset": self.file_offset,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MediaCropChunkCmd:
        raw_box = d.get("box")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            raise BadInputError("IPC field 'box' must be a 4-element list [x0, y0, x1, y1]")
        coords: list[int] = []
        for i, v in enumerate(raw_box):
            if isinstance(v, bool) or not isinstance(v, int):
                raise BadInputError(f"IPC field 'box[{i}]' must be an integer")
            coords.append(v)
        out_w = _req_int(d, "out_w")
        out_h = _req_int(d, "out_h")
        if out_w < 2 or out_h < 2:
            raise BadInputError(f"out_w and out_h must be >= 2, got {out_w}x{out_h}")
        file_offset = _opt_int(d, "file_offset", 0)
        if file_offset < 0:
            raise BadInputError(f"file_offset must be >= 0, got {file_offset}")
        return cls(
            start=_req_int(d, "start"),
            count=_req_int(d, "count"),
            box=(coords[0], coords[1], coords[2], coords[3]),
            out_w=out_w,
            out_h=out_h,
            dir=_req_str(d, "dir"),
            file_offset=file_offset,
        )


@dataclass(frozen=True)
class MediaCropChunkShmCmd:
    start: int
    count: int
    box: tuple[int, int, int, int]
    out_w: int
    out_h: int
    shm_name: str
    frame_offset: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "count": self.count,
            "box": list(self.box),
            "out_w": self.out_w,
            "out_h": self.out_h,
            "shm_name": self.shm_name,
            "frame_offset": self.frame_offset,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MediaCropChunkShmCmd:
        raw_box = d.get("box")
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            raise BadInputError("IPC field 'box' must be a 4-element list [x0, y0, x1, y1]")
        coords: list[int] = []
        for i, v in enumerate(raw_box):
            if isinstance(v, bool) or not isinstance(v, int):
                raise BadInputError(f"IPC field 'box[{i}]' must be an integer")
            coords.append(v)
        out_w = _req_int(d, "out_w")
        out_h = _req_int(d, "out_h")
        if out_w < 2 or out_h < 2:
            raise BadInputError(f"out_w and out_h must be >= 2, got {out_w}x{out_h}")
        frame_offset = _opt_int(d, "frame_offset", 0)
        if frame_offset < 0:
            raise BadInputError(f"frame_offset must be >= 0, got {frame_offset}")
        return cls(
            start=_req_int(d, "start"),
            count=_req_int(d, "count"),
            box=(coords[0], coords[1], coords[2], coords[3]),
            out_w=out_w,
            out_h=out_h,
            shm_name=_req_str(d, "shm_name"),
            frame_offset=frame_offset,
        )


# ---------------------------------------------------------------------------
# Tracker worker commands & events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrackLoadCmd:
    vram_cap_gb: float
    session_id: str
    ckpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"vram_cap_gb": self.vram_cap_gb, "session_id": self.session_id}
        if self.ckpt is not None:
            out["ckpt"] = self.ckpt
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrackLoadCmd:
        return cls(
            vram_cap_gb=_opt_float(d, "vram_cap_gb", 3.2),
            session_id=_req_str(d, "session_id"),
            ckpt=_opt_str(d, "ckpt"),
        )


@dataclass(frozen=True)
class TrackOpenSegmentCmd:
    dir: str
    start_frame: int
    count: int
    proxy_w: int
    proxy_h: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "dir": self.dir,
            "start_frame": self.start_frame,
            "count": self.count,
            "proxy_w": self.proxy_w,
            "proxy_h": self.proxy_h,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrackOpenSegmentCmd:
        return cls(
            dir=_req_str(d, "dir"),
            start_frame=_req_int(d, "start_frame"),
            count=_req_int(d, "count"),
            proxy_w=_req_int(d, "proxy_w"),
            proxy_h=_req_int(d, "proxy_h"),
        )


@dataclass(frozen=True)
class TrackPropagateCmd:
    from_frame: int
    to_frame: int
    direction: str = "forward"

    def to_dict(self) -> dict[str, Any]:
        return {
            "from": self.from_frame,
            "to": self.to_frame,
            "direction": self.direction,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrackPropagateCmd:
        direction = str(d.get("direction", "forward"))
        if direction not in ("forward", "backward", "both"):
            raise BadInputError(f"Invalid direction: {direction!r}")
        return cls(
            from_frame=_req_int(d, "from"),
            to_frame=_req_int(d, "to"),
            direction=direction,
        )


@dataclass(frozen=True)
class TrackDoneEvent:
    count: int
    cancelled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"count": self.count, "cancelled": self.cancelled}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TrackDoneEvent:
        return cls(
            count=_opt_int(d, "count", 0),
            cancelled=_opt_bool(d, "cancelled", False),
        )


# ---------------------------------------------------------------------------
# Matting worker commands & events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatteLoadCmd:
    vram_cap_gb: float
    budget_mp: float = 0.42
    engine: str = "matanyone_e"
    ckpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "vram_cap_gb": self.vram_cap_gb,
            "budget_mp": self.budget_mp,
            "engine": self.engine,
        }
        if self.ckpt is not None:
            out["ckpt"] = self.ckpt
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MatteLoadCmd:
        engine = _opt_str(d, "engine") or "matanyone_e"
        if engine not in ("matanyone_e", "matanyone2"):
            raise BadInputError(f"Unsupported matting engine: {engine!r}")
        return cls(
            vram_cap_gb=_opt_float(d, "vram_cap_gb", 3.2),
            budget_mp=_opt_float(d, "budget_mp", 0.42),
            engine=engine,
            ckpt=_opt_str(d, "ckpt"),
        )


@dataclass(frozen=True)
class MatteRunChunkCmd:
    in_dir: str
    first_mask_png: str
    out_dir: str
    count: int
    warmup: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_dir": self.in_dir,
            "first_mask_png": self.first_mask_png,
            "out_dir": self.out_dir,
            "count": self.count,
            "warmup": self.warmup,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MatteRunChunkCmd:
        count = _req_int(d, "count")
        if count < 1:
            raise BadInputError(f"count must be >= 1, got {count}")
        warmup = _opt_int(d, "warmup", 2)
        return cls(
            in_dir=_req_str(d, "in_dir"),
            first_mask_png=_req_str(d, "first_mask_png"),
            out_dir=_req_str(d, "out_dir"),
            count=count,
            warmup=warmup,
        )


@dataclass(frozen=True)
class MatteRunChunkShmCmd:
    in_shm: str
    seed_shm: str
    out_shm: str
    w: int
    h: int
    count: int
    warmup: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_shm": self.in_shm,
            "seed_shm": self.seed_shm,
            "out_shm": self.out_shm,
            "w": self.w,
            "h": self.h,
            "count": self.count,
            "warmup": self.warmup,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MatteRunChunkShmCmd:
        w = _req_int(d, "w")
        h = _req_int(d, "h")
        count = _req_int(d, "count")
        if w < 2 or h < 2:
            raise BadInputError(f"w and h must be >= 2, got {w}x{h}")
        if count < 1:
            raise BadInputError(f"count must be >= 1, got {count}")
        warmup = _opt_int(d, "warmup", 2)
        return cls(
            in_shm=_req_str(d, "in_shm"),
            seed_shm=_req_str(d, "seed_shm"),
            out_shm=_req_str(d, "out_shm"),
            w=w,
            h=h,
            count=count,
            warmup=warmup,
        )


@dataclass(frozen=True)
class MatteDoneEvent:
    count: int
    cancelled: bool = False
    med_ms: float = 0.0
    p95_ms: float = 0.0
    peak_vram_bytes: int = 0
    nvml_used_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "cancelled": self.cancelled,
            "med_ms": self.med_ms,
            "p95_ms": self.p95_ms,
            "peak_vram_bytes": self.peak_vram_bytes,
            "nvml_used_bytes": self.nvml_used_bytes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MatteDoneEvent:
        return cls(
            count=_opt_int(d, "count", 0),
            cancelled=_opt_bool(d, "cancelled", False),
            med_ms=_opt_float(d, "med_ms", 0.0),
            p95_ms=_opt_float(d, "p95_ms", 0.0),
            peak_vram_bytes=_opt_int(d, "peak_vram_bytes", 0),
            nvml_used_bytes=_opt_int(d, "nvml_used_bytes", 0),
        )


# ---------------------------------------------------------------------------
# Export worker commands & shared progress
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExportStartCmd:
    mode: str
    preset: str
    dest: str
    w: int
    h: int
    fps_num: int
    fps_den: int
    frame_count: int
    source_path: str | None = None
    timecode: str | None = None
    color_tags: dict[str, Any] | None = None
    sample_aspect_ratio: str | None = None
    overwrite: bool = False
    reserve_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "preset": self.preset,
            "dest": self.dest,
            "w": self.w,
            "h": self.h,
            "fps_num": self.fps_num,
            "fps_den": self.fps_den,
            "frame_count": self.frame_count,
            "source_path": self.source_path,
            "timecode": self.timecode,
            "color_tags": self.color_tags,
            "sample_aspect_ratio": self.sample_aspect_ratio,
            "overwrite": self.overwrite,
            "reserve_bytes": self.reserve_bytes,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExportStartCmd:
        raw_color = d.get("color_tags")
        color_tags = dict(raw_color) if isinstance(raw_color, dict) else None
        return cls(
            mode=_req_str(d, "mode"),
            preset=_req_str(d, "preset"),
            dest=_req_str(d, "dest"),
            w=_req_int(d, "w"),
            h=_req_int(d, "h"),
            fps_num=_req_int(d, "fps_num"),
            fps_den=_req_int(d, "fps_den"),
            frame_count=_req_int(d, "frame_count"),
            source_path=_opt_str(d, "source_path"),
            timecode=_opt_str(d, "timecode"),
            color_tags=color_tags,
            sample_aspect_ratio=_opt_str(d, "sample_aspect_ratio"),
            overwrite=_opt_bool(d, "overwrite", False),
            reserve_bytes=_opt_int(d, "reserve_bytes", 0),
        )


@dataclass(frozen=True)
class ProgressEvent:
    done: int
    total: int
    eta_s: float = 0.0
    gpu_ms: float = 0.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProgressEvent:
        stage_ms = d.get("stage_ms")
        gpu_ms = float(stage_ms.get("gpu", 0.0)) if isinstance(stage_ms, dict) else 0.0
        return cls(
            done=_opt_int(d, "done", 0),
            total=max(1, _opt_int(d, "total", 1)),
            eta_s=_opt_float(d, "eta_s", 0.0),
            gpu_ms=gpu_ms,
        )
