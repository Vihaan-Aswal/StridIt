"""Out-of-process media worker (M1-05, M1-10, FR-M02, FR-M04, docs/04 §2.1).

Handles ``media.open``, ``media.frame``, ``media.full_frame``,
``media.proxy_segment``, ``media.crop_chunk``, ``media.close``, and ``shm.ack``
while keeping the source video strictly read-only.
"""

from __future__ import annotations

import contextlib
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vmt.core.config import load_config
from vmt.core.errors import BadInputError
from vmt.core.ipc_schemas import MediaCropChunkShmCmd
from vmt.core.protocol import Message
from vmt.core.shm import ShmChunkBuffer, ShmSenderChannel
from vmt.pipeline.cache import compute_proxy_cache_budget_bytes
from vmt.pipeline.decoder import FrameDecoder
from vmt.pipeline.proxy import ProxyService
from vmt.pipeline.sourceinfo import probe_source
from vmt.pipeline.timing import build_frame_index
from vmt.workers.base import WorkerBase


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise BadInputError(f"'{name}' must be an integer, got {type(value).__name__}")
    return value


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BadInputError(f"'{name}' must be a non-empty string")
    return value


def _encode_jpeg_q95(rgb: np.ndarray[Any, np.dtype[np.uint8]]) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise BadInputError("Failed to encode JPEG frame")
    return bytes(buf.tobytes())


class MediaWorker(WorkerBase):
    """Media worker providing frame-accurate decode, cached proxies, and JPEG chunks."""

    role = "media"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._decoder: FrameDecoder | None = None
        self._proxy: ProxyService | None = None
        self._shm: ShmSenderChannel | None = None

        self.register("media.open", self._handle_open)
        self.register("media.frame", self._handle_frame)
        self.register("media.full_frame", self._handle_full_frame)
        self.register("media.proxy_segment", self._handle_proxy_segment)
        self.register("media.crop_chunk", self._handle_crop_chunk)
        self.register("media.crop_chunk_shm", self._handle_crop_chunk_shm)
        self.register("media.close", self._handle_close)
        self.register("shm.ack", self._handle_shm_ack)

    def _require_open(self) -> tuple[FrameDecoder, ProxyService, ShmSenderChannel]:
        if self._decoder is None or self._proxy is None or self._shm is None:
            raise BadInputError("No media file is currently open")
        return self._decoder, self._proxy, self._shm

    def _close_media(self) -> None:
        if self._proxy is not None:
            with contextlib.suppress(Exception):
                self._proxy.close()
            self._proxy = None
        if self._decoder is not None:
            with contextlib.suppress(Exception):
                self._decoder.close()
            self._decoder = None
        if self._shm is not None:
            with contextlib.suppress(Exception):
                self._shm.close()
            self._shm = None

    def _handle_open(self, msg: Message) -> dict[str, Any]:
        self._close_media()

        path_str = _require_str(msg.payload.get("path"), "path")
        raw_session_id = msg.payload.get("session_id")
        session_id = (
            raw_session_id.strip()
            if isinstance(raw_session_id, str) and raw_session_id.strip()
            else uuid.uuid4().hex[:8]
        )

        raw_session_dir = msg.payload.get("session_dir")
        proxy_dir: Path | None = None
        if raw_session_dir is not None:
            session_dir_str = _require_str(raw_session_dir, "session_dir")
            proxy_dir = Path(session_dir_str) / "proxy"

        cfg = load_config()
        raw_max_h = msg.payload.get("proxy_max_h", cfg.proxy_max_h)
        max_h = _require_int(raw_max_h, "proxy_max_h")
        if max_h < 2:
            raise BadInputError(f"proxy_max_h must be >= 2, got {max_h}")

        info = probe_source(path_str)
        frame_index = build_frame_index(path_str, source_info=info)
        decoder = FrameDecoder(path_str, source_info=info, frame_index=frame_index).open()
        try:
            cache_bytes = compute_proxy_cache_budget_bytes(cfg.ram_budget_gb)
            proxy = ProxyService(
                decoder,
                proxy_dir=proxy_dir,
                max_h=max_h,
                max_cache_bytes=cache_bytes,
            ).open()
            shm = ShmSenderChannel(session_id, self.role)
        except BaseException:
            decoder.close()
            raise

        self._decoder = decoder
        self._proxy = proxy
        self._shm = shm
        payload = info.to_dict()
        if abs(frame_index.start_offset_s) > 1e-3:
            if abs(float(payload.get("start_time_s", 0.0))) <= 1e-3:
                payload["start_time_s"] = frame_index.start_offset_s
            warnings_list = list(payload.get("warnings", []))
            if "start_time_offset" not in warnings_list:
                warnings_list.append("start_time_offset")
            payload["warnings"] = warnings_list
        return payload

    def _handle_frame(self, msg: Message) -> dict[str, Any]:
        _decoder, proxy, shm = self._require_open()
        index = _require_int(msg.payload.get("index"), "index")
        raw_max_h = msg.payload.get("max_h")
        max_h: int | None = None
        if raw_max_h is not None:
            max_h = _require_int(raw_max_h, "max_h")
            if max_h < 2:
                raise BadInputError(f"max_h must be >= 2, got {max_h}")

        rgb = proxy.get_frame(index, max_h=max_h)
        h, w, _ = rgb.shape
        desc = shm.send_frame(rgb.tobytes(), w=w, h=h, fmt="rgb24", timeout_sec=5.0)
        return desc.to_dict()

    def _handle_full_frame(self, msg: Message) -> dict[str, Any]:
        decoder, _proxy, shm = self._require_open()
        index = _require_int(msg.payload.get("index"), "index")
        rgb = decoder.decode_frame(index)
        h, w, _ = rgb.shape
        desc = shm.send_frame(rgb.tobytes(), w=w, h=h, fmt="rgb24", timeout_sec=5.0)
        return desc.to_dict()

    def _validate_range(self, decoder: FrameDecoder, start: int, count: int) -> None:
        total = decoder.frame_index.frame_count
        if start < 0 or count < 1 or (start + count) > total:
            raise BadInputError(
                f"Invalid frame range start={start}, count={count} for {total} frames"
            )

    def _handle_proxy_segment(self, msg: Message) -> dict[str, Any]:
        decoder, proxy, _shm = self._require_open()
        start = _require_int(msg.payload.get("start"), "start")
        count = _require_int(msg.payload.get("count"), "count")
        self._validate_range(decoder, start, count)

        out_dir = Path(_require_str(msg.payload.get("dir"), "dir"))
        out_dir.mkdir(parents=True, exist_ok=True)

        raw_max_h = msg.payload.get("max_h")
        max_h: int | None = None
        if raw_max_h is not None:
            max_h = _require_int(raw_max_h, "max_h")
            if max_h < 2:
                raise BadInputError(f"max_h must be >= 2, got {max_h}")

        for offset in range(count):
            rgb = proxy.get_frame(start + offset, max_h=max_h)
            jpeg_bytes = _encode_jpeg_q95(rgb)
            (out_dir / f"{offset:05d}.jpg").write_bytes(jpeg_bytes)

        return {"dir": str(out_dir), "count": count}

    def _handle_crop_chunk(self, msg: Message) -> dict[str, Any]:
        decoder, _proxy, _shm = self._require_open()
        start = _require_int(msg.payload.get("start"), "start")
        count = _require_int(msg.payload.get("count"), "count")
        self._validate_range(decoder, start, count)

        raw_box = msg.payload.get("box")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            raise BadInputError("'box' must be a 4-element list [x0, y0, x1, y1]")
        x0 = _require_int(raw_box[0], "box[0]")
        y0 = _require_int(raw_box[1], "box[1]")
        x1 = _require_int(raw_box[2], "box[2]")
        y1 = _require_int(raw_box[3], "box[3]")
        disp_w = decoder.source_info.display_w
        disp_h = decoder.source_info.display_h
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or x1 > disp_w or y1 > disp_h:
            raise BadInputError(
                f"Crop box [{x0}, {y0}, {x1}, {y1}] out of bounds for {disp_w}x{disp_h}"
            )

        out_w = _require_int(msg.payload.get("out_w"), "out_w")
        out_h = _require_int(msg.payload.get("out_h"), "out_h")
        if out_w < 2 or out_h < 2:
            raise BadInputError(f"out_w and out_h must be >= 2, got {out_w}x{out_h}")

        out_dir = Path(_require_str(msg.payload.get("dir"), "dir"))
        out_dir.mkdir(parents=True, exist_ok=True)
        raw_file_offset = msg.payload.get("file_offset", 0)
        file_offset = _require_int(raw_file_offset, "file_offset")
        if file_offset < 0:
            raise BadInputError(f"file_offset must be >= 0, got {file_offset}")

        crop_w = x1 - x0
        crop_h = y1 - y0
        interp = cv2.INTER_AREA if (out_w <= crop_w and out_h <= crop_h) else cv2.INTER_LINEAR

        for offset in range(count):
            full = decoder.decode_frame(start + offset)
            crop = full[y0:y1, x0:x1]
            if crop.shape[1] != out_w or crop.shape[0] != out_h:
                resized = cv2.resize(crop, (out_w, out_h), interpolation=interp)
                crop_rgb = np.ascontiguousarray(resized, dtype=np.uint8)
            else:
                crop_rgb = np.ascontiguousarray(crop, dtype=np.uint8)
            jpeg_bytes = _encode_jpeg_q95(crop_rgb)
            (out_dir / f"{file_offset + offset:05d}.jpg").write_bytes(jpeg_bytes)

        return {"dir": str(out_dir), "count": count}

    def _handle_crop_chunk_shm(self, msg: Message) -> dict[str, Any]:
        """Decode and crop frames directly into a caller-owned SHM chunk buffer (v0.2-B)."""
        decoder, _proxy, _shm = self._require_open()
        cmd = MediaCropChunkShmCmd.from_dict(msg.payload)
        self._validate_range(decoder, cmd.start, cmd.count)

        x0, y0, x1, y1 = cmd.box
        disp_w = decoder.source_info.display_w
        disp_h = decoder.source_info.display_h
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or x1 > disp_w or y1 > disp_h:
            raise BadInputError(
                f"Crop box [{x0}, {y0}, {x1}, {y1}] out of bounds for {disp_w}x{disp_h}"
            )

        crop_w = x1 - x0
        crop_h = y1 - y0
        interp = (
            cv2.INTER_AREA if (cmd.out_w <= crop_w and cmd.out_h <= crop_h) else cv2.INTER_LINEAR
        )
        frame_bytes = cmd.out_w * cmd.out_h * 3
        end_byte = (cmd.frame_offset + cmd.count) * frame_bytes

        with ShmChunkBuffer(cmd.shm_name, create=False) as shm_buf:
            if end_byte > shm_buf.nbytes:
                raise BadInputError(
                    f"SHM buffer {cmd.shm_name!r} too small ({shm_buf.nbytes} < {end_byte})"
                )
            dest_view = np.ndarray(
                (cmd.frame_offset + cmd.count, cmd.out_h, cmd.out_w, 3),
                dtype=np.uint8,
                buffer=shm_buf.buf,
            )
            for offset in range(cmd.count):
                full = decoder.decode_frame(cmd.start + offset)
                crop = full[y0:y1, x0:x1]
                if crop.shape[1] != cmd.out_w or crop.shape[0] != cmd.out_h:
                    resized = cv2.resize(crop, (cmd.out_w, cmd.out_h), interpolation=interp)
                    dest_view[cmd.frame_offset + offset] = resized
                else:
                    dest_view[cmd.frame_offset + offset] = crop

        return {"shm_name": cmd.shm_name, "count": cmd.count}

    def _handle_close(self, _msg: Message) -> dict[str, Any]:
        self._close_media()
        return {}

    def _handle_shm_ack(self, msg: Message) -> dict[str, Any]:
        shm_name = _require_str(msg.payload.get("shm"), "shm")
        acked = self._shm.ack(shm_name) if self._shm is not None else False
        return {"shm": shm_name, "acked": acked}

    def on_shutdown(self) -> None:
        self._close_media()
